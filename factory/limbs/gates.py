"""Limb section gates: PROVISIONAL placeholders over `limbfacts`.

WHY THESE EXIST. The candidate that reached Gary's rest-form checkpoint
on 2026-09-27 (`e98e90a6`, replay R1) measured, on true plane-cut
sections (`docs/r14/evidence/replay-r1/limbs/01-first-failure.md`): a
forearm crushed to 0.78 of its rest area at the runtime's own neutral
and 0.38 under supination, a palm at 0.71 before any gesture, and a
surface bunched to 1.49x beside an elbow crease whose own stations
self-intersect -- and not one gate in the library reads a section. So
each of those defects gets a rule here that carries the number the
failing candidate measured, the way `factory.motion.gates` records its
own.

EVERY LIMIT HERE IS A PLACEHOLDER, AND EVERY GATE SAYS SO. Each gate is
declared `provisional=True`, which `GateSet.from_contract` refuses to
let a motion contract list under `required_gates`. The limits are
derived from exactly two things the unit suite already proves, and
from nothing measured on any candidate:

  * a rigid copy measures 1.000 at every station
    (`test_rigid_transform_with_following_frame_gives_ratio_one`,
    within 1e-9) -- so 1.0 is what "unchanged" reads;
  * the instrument's own polygon resolution is one percent
    (`test_cut_between_rows_has_128_crossings_and_stays_within_1pct`)
    -- so a ratio inside 1.0 +/- 0.01 is not a measured change.

A `ge` limit is therefore 1.0 - RESOLUTION and a `le` limit
1.0 + RESOLUTION: the strictest reading the instrument can honestly
give, which refuses ANY measured loss. How much loss is acceptable --
whether a palm at 0.93 of its source is a defect or a style -- is a
number this module does not know and does not invent. Gary sets it,
and until he does these are PROPOSED, NOT GARY-RATIFIED, and
observational. Nothing was tuned so that any candidate passes.

WHAT EACH GATE KEEPS SEPARATE. These gates read a Blender census of a
replayed pose (deformation verification) and, for two of them, a Unity
runtime reading (execution certification). Neither is Gary's visual
acceptance, which no number here replaces; and a PASS on every one of
them says the sections did not collapse, not that the arm looks right.

THIS MODULE DOES NOT REGISTER ITSELF ON IMPORT. `register_all()` is a
call, as in `factory.qa.armgates` and `factory.motion.rigweights`, and
`factory.motion.gates._resolvable_library` joins `GATES` as a view so a
contract may name them without `len(GATE_LIBRARY)` depending on who
imported first.
"""
from __future__ import annotations

from factory.motion.gates import Gate

from . import limbfacts as LF

#: What a rigid copy of a limb measures at every station: the
#: rigid-transform control in `tests/unit/limbs/test_limbs_sections.py`
#: proves it to 1e-9 with the frame following the mesh.
RIGID_RATIO = 1.0
#: The section instrument's own resolution, from the same suite: a cut
#: between vertex rows (128 crossings) lands within one percent of the
#: analytic area, and a 64-gon carries 0.16% less area than its circle.
#: A ratio inside RIGID_RATIO +/- RESOLUTION is not a measured change.
RESOLUTION = 0.01

#: The names of the recorded negative controls, so a test can build the
#: control facts under the same key the gate names.
CONTROL_REST = "e98e90a6 rest census against its approved sources"
CONTROL_ALL_POSES = "e98e90a6 posed census, every replayed Unity pose"
CONTROL_NEUTRAL = "e98e90a6 posed census, the runtime's neutral only (arm.forward / arm.overhead)"
CONTROL_HELPER = "synthetic_undriven_helper"
CONTROL_RUNTIME = "synthetic_runtime_off_control"

PROVISIONAL_WHY = (
    "the limit is the instrument's own resolution around what a rigid copy "
    "measures (1.0 +/- 0.01): the strictest reading the section census can "
    "honestly give, and NOT an acceptance figure. How much section loss is "
    "acceptable is Gary's number; until he sets it this gate observes and "
    "does not certify")
EXPIRES_WHEN = (
    "Gary ratifies a limit for this gate against matched clay renders of the "
    "stations it reads, and a motion contract records that limit under "
    "`thresholds` with the evidence named")

_RATIO_UNIT = "ratio of section area/depth; 1.0 is unchanged"


def _runtime_matches_control(values):
    """The runtime skin against the solver's linear blend, judged
    against the reading's OWN declared noise floor rather than a
    millimetre constant written here. `limbfacts` files both numbers
    only from a reading its verifier marked PASS."""
    worst = float(values[f"{LF.SECTION}.{LF.DISAGREEMENT_FACT}"])
    tol = float(values[f"{LF.SECTION}.{LF.TOLERANCE_FACT}"])
    return (worst <= tol,
            {"max_disagreement_mm": round(worst, 4), "tolerance_mm": round(tol, 4)},
            {"max_disagreement_mm": "<= the reading's declared tolerance"})


def _build_gates():
    ge = RIGID_RATIO - RESOLUTION
    le = RIGID_RATIO + RESOLUTION
    prov = dict(provisional=True, provisional_why=PROVISIONAL_WHY)
    L = LF.SECTION
    return [
        Gate("limb_section_valid",
             "every rest station of every censused segment must cut to ONE "
             "closed ring enclosing the limb axis: the fact is the least "
             "valid fraction over sides and segments. A station the "
             "instrument could not section is not evidence about that "
             "station, and a segment mostly made of such stations has "
             "mostly not been measured. On e98e90a6 at rest the Right hand "
             "cut 7 of 11 stations; the rest were two rings or open. "
             "PROVISIONAL at 1.0 (the closed analytic tubes cut every "
             "station): an A-posed armpit cuts the torso by geometry, and "
             "which stations a contract may exclude is Gary's decision, "
             "not this gate's",
             [f"{L}.{LF.VALID_FACT}"],
             kind="ge", limit=RIGID_RATIO,
             fails_on={CONTROL_REST: 0.6364},
             unit="fraction of rest stations that are VALID sections",
             **prov),
        Gate("limb_forearm_rest_depth",
             "the forearm's rest depth may not fall below its approved "
             "source at any station both censuses cut. Depth is the extent "
             "across the flexion axis, which is what a flattened wrist "
             "loses while its width grows. e98e90a6's Left forearm reads "
             "0.77 of the body source's depth at station 0.92 (0.86 on the "
             "Right) and 0.98-1.03 proximal of 0.83: the wrist band, and "
             "only the wrist band, is flatter than the source. "
             "PROVISIONAL at 1.0 - RESOLUTION",
             [f"{L}.forearm.rest_depth_ratio_vs_source_min"],
             kind="ge", limit=ge,
             fails_on={CONTROL_REST: 0.77},
             unit=_RATIO_UNIT, **prov),
        Gate("limb_palm_rest_area",
             "the palm's rest section area may not fall below its approved "
             "hand source at any station both censuses cut. e98e90a6 reads "
             "0.92-0.95 of the source across the palm, on both hands: a "
             "uniform construction loss of six to eight percent that Gary "
             "ruled is to be restored towards the source. PROVISIONAL at "
             "1.0 - RESOLUTION",
             [f"{L}.hand.rest_area_ratio_vs_source_min"],
             kind="ge", limit=ge,
             fails_on={CONTROL_REST: 0.92},
             unit=_RATIO_UNIT, **prov),
        Gate("limb_forearm_posed_area",
             "under every replayed pose the forearm may not lose section "
             "area against its own rest at any station the posed census "
             "cuts VALID. e98e90a6 reads 0.78 at station 0.92 at the "
             "runtime's own neutral (Get/SetHumanPose round trip; "
             "arm.forward and arm.overhead measure the same) and 0.38 at "
             "station 0.08 under supination: the skin is twisted before "
             "any animation plays. PROVISIONAL at 1.0 - RESOLUTION",
             [f"{L}.forearm.posed_area_ratio_vs_rest_min"],
             kind="ge", limit=ge,
             fails_on={CONTROL_ALL_POSES: 0.38, CONTROL_NEUTRAL: 0.78},
             unit=_RATIO_UNIT, **prov),
        Gate("limb_palm_posed_area",
             "under every replayed pose the palm may not lose section area "
             "against its own rest at any station the posed census cuts "
             "VALID. e98e90a6's palm reads 0.71 at station 0.08 at the "
             "runtime's neutral, before any hand gesture, and 0.73 in the "
             "fist; the wrist-extension stations that self-intersect are "
             "excluded by validity, not by this gate. PROVISIONAL at "
             "1.0 - RESOLUTION",
             [f"{L}.hand.posed_area_ratio_vs_rest_min"],
             kind="ge", limit=ge,
             fails_on={CONTROL_ALL_POSES: 0.71, CONTROL_NEUTRAL: 0.71},
             unit=_RATIO_UNIT, **prov),
        Gate("limb_elbow_crease_bunching",
             "in an elbow pose the section either side of the crease -- the "
             "last upper-arm station and the first forearm station -- may "
             "not grow past its rest area: growth there is the surface "
             "piling up beside a crease whose own stations are INVALID. "
             "e98e90a6 at arm.elbow_90 reads 1.48 / 1.49 at forearm 0.08 "
             "and 1.29 / 1.33 at upper_arm 0.92, a single hinge with no "
             "support. PROVISIONAL at 1.0 + RESOLUTION",
             [f"{L}.{LF.ELBOW_FACT}"],
             kind="le", limit=le,
             fails_on={CONTROL_ALL_POSES: 1.49},
             unit=_RATIO_UNIT, **prov),
        Gate("limb_helper_driven",
             "every twist or corrective helper the runtime reading exercised "
             "must have moved: a helper that exists and does nothing is the "
             "difference between what the weights say and what the headset "
             "shows. The fact is True only when a helper was exercised and "
             "drove, False when the reader's HELPER_UNDRIVEN detector fired, "
             "and ABSENT -- never True -- when no reading exists, the "
             "reading is INVALID for another reason, or no pose exercised a "
             "helper. No candidate's runtime has been read yet "
             "(limb-runtime-1 is not compiled), so the control is synthetic",
             [f"{L}.{LF.HELPER_FACT}"],
             kind="eq", equals=True,
             fails_on={CONTROL_HELPER: False},
             unit="driven",
             absolute=True,
             absolute_why="a helper drives or it does not; there is no "
                          "avatar-relative fraction of a helper doing nothing",
             provisional=True,
             provisional_why=("the reader's HELPER_MIN_DEG / HELPER_SOURCE_DEG "
                              "floors are noise floors and no runtime has "
                              "been read; observational until one has")),
        Gate("limb_runtime_matches_control",
             "the runtime's skinned surface must sit within the reading's "
             "own declared noise floor of the solver's linear blend of the "
             "same bones, at every pose read. Both numbers come from the "
             "reading: the worst per-pose disagreement and the tolerance "
             "the dump declares, and neither is filed from a reading the "
             "verifier marked INVALID. A runtime that differs by design "
             "(dual quaternion, a blend shape) reads as a FAIL that names "
             "the mechanism, which is the finding, not a defect in the "
             "gate. No runtime has been read yet, so the control is "
             "synthetic",
             [f"{L}.{LF.DISAGREEMENT_FACT}", f"{L}.{LF.TOLERANCE_FACT}"],
             check=_runtime_matches_control,
             fails_on={CONTROL_RUNTIME: {"max_disagreement_mm": 5.0,
                                         "tolerance_mm": 1.0}},
             unit="mm against the reading's declared tolerance",
             absolute=True,
             absolute_why="a round trip that is supposed to reproduce the "
                          "solver's surface is judged against the reading's "
                          "own noise floor, in its own units, not against "
                          "the avatar's size",
             provisional=True,
             provisional_why=("no runtime has been read; the tolerance is "
                              "the dump's own declaration and nothing has "
                              "calibrated what a headset resolves")),
    ]


#: The gates, in the order the defects are recorded.
GATES = tuple(_build_gates())

#: By name, for a contract to select from.
BY_NAME = {gate.name: gate for gate in GATES}

#: The names, so a motion contract can tolerate them as a set.
REGISTERED_GATE_NAMES = tuple(gate.name for gate in GATES)


def contract_rows() -> list:
    """The `tolerated_unmeasured` rows a motion contract needs in order
    to OBSERVE these gates: each provisional, with the why and the
    expiry the schema requires. This is what a later, separate decision
    would paste into a contract; nothing here writes one."""
    return [{"gate": gate.name, "provisional": True,
             "why": gate.provisional_why, "expires_when": EXPIRES_WHEN}
            for gate in GATES]


def register_all(replace: bool = False):
    """Add every limb gate to the live library. A CALL, never an import
    side effect -- see the module docstring."""
    from factory.motion import gates as library
    return [library.register(gate, replace=replace) for gate in GATES]


def evaluate(facts, gates=None):
    """Every limb gate's verdict against one facts document."""
    return [gate.evaluate(facts) for gate in (gates or GATES)]
