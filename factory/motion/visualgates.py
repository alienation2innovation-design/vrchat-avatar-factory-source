"""The four gates that ask whether anybody actually LOOKED.

`factory/motion/gates.py` declares 43 library gates. Measured at this
lane's base, NOT ONE OF THEM IS VISUAL and not one reads a fact under
`visual.`:

    >>> vis = [n for n, g in GATE_LIBRARY.items()
    ...        if any(k.startswith("visual.") for k in g.needs)]
    >>> vis
    []

That is not a gap in the list. That is the exact mechanism by which
the Zyvrax arms passed everything the factory had and still looked
wrong, and `CLAUDE.md` states the rule these gates exist to carry:

    A NUMERIC ANATOMY PASS IS NOT A VISUAL ANATOMY PASS.

The lane's own negative control is a real one. `docs/r14/
ZYVRAX-LIMB-CANDIDATE.md` section 5 records candidate R1, "an
isotropic ring": its number IMPROVED -- `biceps_over_supracondylar`
1.049 -> 1.365 -- and it "rendered as a sausage". It was rejected on
the picture, against a number that had improved. No gate in the
library could have caught that, because every one of them was reading
a number.

WHAT THESE GATES DO NOT DO, which matters more than what they do
--------------------------------------------------------------------

1. THEY DO NOT DECIDE. `visual_review_approved` READS
   `visual.review_approved`. It does not compute it, does not infer
   it from the presence of renders, and does not go looking for it.
   A review packet can prove its own images exist; it can never
   approve itself. The only legitimate source of that flag is the
   human verdict path (`factory/chronicle/verdict.py`). Gary is the
   visual gate, and a module that could set this flag would be a
   module that could forge his signature.

2. THEY DO NOT INVENT A THRESHOLD. `visual_silhouette_deviation`
   ships with NO number. There is no default in this file and no
   constant to find. Until a motion contract supplies a limit with
   its own authority, the gate is UNMEASURED -- never PASS. A
   threshold a gate chose for itself is a gate grading its own
   homework.

3. THEY DO NOT REGISTER ON IMPORT. `register_all()` is a call. This
   is the same discipline `factory/motion/rigweights.py` keeps, for
   the same reason: `GATE_LIBRARY` must mean "the gates registered
   right now" and not "whatever happened to be imported first", or a
   count guard passes or fails on TEST ORDER.

4. THEY ARE NOT REQUIRED BY ANY CONTRACT, and this lane did not make
   them so. Flipping a gate to `required_gates` is a release-
   authority change. These four exist, register on request, and are
   proven to fail on a genuinely rejected candidate. Wiring them into
   a contract is somebody else's decision, deliberately.

AND ABOVE ALL: A MISSING VISUAL FACT IS UNMEASURED, NEVER PASS. An
absence is not an approval. That is the single property the whole
module is built to hold, and every branch below is driven to failure
against it in `tests/unit/motion/test_visual_gates.py`.

PURE PYTHON, like the library it extends. These take a dict of facts,
not a Blender object, not an image, and not a render. Whether a render
LOOKS right is not a thing this file can know -- it is a thing a
person says, upstream, and this file only refuses to pretend it was
said when it was not.
"""
from __future__ import annotations

from factory.motion.gates import (
    UNMEASURED,
    Gate,
    ThresholdError,
    register,
)

#: The dotted prefix every fact these gates read lives under. Named
#: once so the report, the tests and the gates cannot drift apart.
VISUAL_NAMESPACE = "visual"

#: The sentinel the threshold-less gate reports as missing. It is not
#: a fact path, and it is deliberately not spelled like one: what is
#: absent is the CONTRACT'S limit, not the avatar's measurement, and
#: a reader who cannot tell those apart will go looking for a probe
#: that was never the problem.
MISSING_THRESHOLD = "<contract-supplied threshold>"


class ContractThresholdGate(Gate):
    """A gate with no limit until a contract with authority gives it one.

    `Gate` assumes a `le` gate knows its own limit; the whole point of
    this one is that it must not. Rather than author a number here --
    which is the failure mode the brief names, a gate grading its own
    homework -- the limit stays `None` and every evaluation returns
    UNMEASURED until `with_threshold()` produces a copy that has one.

    UNMEASURED and not FAIL, deliberately. A silhouette nobody set a
    limit for has not been found deviant; it has not been looked at.
    Those are different statements and the library already refuses to
    collapse them.
    """

    def evaluate(self, facts) -> dict:
        if self.limit is None:
            # Report the fact as missing too when it is, so a reader
            # is never told to go fix a contract when the probe also
            # never ran.
            missing = [MISSING_THRESHOLD]
            for key in self.needs:
                if _read(facts, key) is None:
                    missing.append(key)
            return {"gate": self.name,
                    "status": UNMEASURED,
                    "missing": missing,
                    "describe": self.describe,
                    "why_unmeasured": (
                        "no motion contract has supplied a limit for "
                        "this gate; a default authored in the module "
                        "would be a pass mark nobody measured")}
        return super().evaluate(facts)


def _read(facts, path, default=None):
    """`gates._get`, reached through the public surface.

    Imported by value rather than reimplemented so the two can never
    disagree about what a missing key is.
    """
    from factory.motion.gates import _get
    return _get(facts, path, default)


# --------------------------------------------------------------------
# The four gates
# --------------------------------------------------------------------

def _build_gates():
    return [
        Gate("visual_review_approved",
             "a human has LOOKED at this candidate's renders and "
             "approved what it looks like. Not that the renders "
             "exist, not that the numbers are green -- that a person "
             "saw it and said yes. The flag's only legitimate source "
             "is the human verdict path; this gate reads it and may "
             "never set it",
             [f"{VISUAL_NAMESPACE}.review_approved"],
             kind="eq", equals=True,
             # MEASURED, in the sense that matters: the rejection is
             # on the record. `docs/r14/ZYVRAX-LIMB-CANDIDATE.md` #5
             # R1 -- the isotropic ring whose number improved and
             # which "rendered as a sausage".
             fails_on={"z10_r1_isotropic_ring": False},
             unit="human verdict",
             absolute=True,
             absolute_why="an approval is a person saying yes; there "
                          "is no avatar-relative version of a human "
                          "verdict, and nothing about a smaller "
                          "avatar makes a partial approval into a "
                          "whole one",
             anatomy_scaled=False),
        Gate("visual_matched_renders_present",
             "the matched before/after renders this candidate would "
             "be judged on actually exist. This is the WEAK half of "
             "the pair on purpose: it proves a packet was built, and "
             "it proves nothing whatever about what the packet shows",
             [f"{VISUAL_NAMESPACE}.matched_renders_present"],
             kind="eq", equals=True,
             fails_on={"z10_r1_isotropic_ring": False},
             unit="renders present",
             absolute=True,
             absolute_why="presence or absence of a file is not a "
                          "quantity that scales with the avatar",
             anatomy_scaled=False),
        Gate("visual_runtime_screenshots_present",
             "screenshots of the candidate in the RUNTIME exist -- "
             "the thing worn in a headset, not the thing rendered by "
             "the builder. An offline render agreeing with itself is "
             "the loop that shipped an arm nobody had seen in VRChat",
             [f"{VISUAL_NAMESPACE}.runtime_screenshots_present"],
             kind="eq", equals=True,
             fails_on={"z10_r1_isotropic_ring": False},
             unit="screenshots present",
             absolute=True,
             absolute_why="presence or absence of a capture is not a "
                          "quantity that scales with the avatar",
             anatomy_scaled=False),
        ContractThresholdGate(
            "visual_silhouette_deviation",
            "how far the candidate's silhouette departs from the "
            "approved reference. THE LIMIT IS NOT IN THIS MODULE and "
            "there is no default: a motion contract supplies it with "
            "its own authority, or this gate stays UNMEASURED. R1 is "
            "why the number alone is not enough either -- a "
            "silhouette can sit inside any band you like and still "
            "read as a sausage",
            [f"{VISUAL_NAMESPACE}.silhouette_deviation"],
            kind="le", limit=None,
            fails_on={},
            unit="deviation (units are the contract's to declare)",
            absolute=False,
            anatomy_scaled=True),
    ]


#: The four gates, in the order the report declares them.
GATES = tuple(_build_gates())

#: By name, for a contract -- or a test -- to select from.
BY_NAME = {gate.name: gate for gate in GATES}

#: The names, so a motion contract could require them as a set. That
#: NO CONTRACT DOES is this lane's deliberate scope boundary, not an
#: oversight: see the module docstring, point 4.
REGISTERED_GATE_NAMES = tuple(gate.name for gate in GATES)

#: The one gate whose value a human, and only a human, may originate.
#: Named so a later reader can check nothing in the factory writes it.
HUMAN_ORIGINATED_FACTS = (f"{VISUAL_NAMESPACE}.review_approved",)


def register_all(replace: bool = False):
    """Put the four visual gates into `gates.GATE_LIBRARY`.

    `gates.register` exists for exactly this -- "later waves add gates
    from their own modules" -- so this module does not edit
    `gates.py`. Importing this module does NOT register: registration
    is a call, so a test can import the definitions and inspect them
    without mutating a process-wide library.
    """
    return [register(gate, replace=replace) for gate in GATES]


def evaluate_visual(facts, library=None) -> dict:
    """Every visual gate against one candidate's facts.

    Returns gate id -> report, in declaration order. Nothing here
    aggregates to a single verdict on purpose: `summarise` in the
    library already does that, and a second summariser is a second
    place for UNMEASURED to be quietly counted as PASS.
    """
    gates = GATES if library is None else tuple(library)
    return {gate.name: gate.evaluate(facts) for gate in gates}


def approves(facts, library=None) -> bool:
    """True only when EVERY visual gate returned PASS.

    Written as an explicit all-PASS test rather than "no FAIL",
    because the difference between those two is the entire bug this
    module exists to prevent: a candidate nobody looked at has no
    FAILs either.
    """
    from factory.motion.gates import PASS
    reports = evaluate_visual(facts, library=library)
    return bool(reports) and all(
        row["status"] == PASS for row in reports.values())


__all__ = [
    "GATES", "BY_NAME", "REGISTERED_GATE_NAMES",
    "HUMAN_ORIGINATED_FACTS", "VISUAL_NAMESPACE", "MISSING_THRESHOLD",
    "ContractThresholdGate", "register_all", "evaluate_visual",
    "approves", "ThresholdError",
]
