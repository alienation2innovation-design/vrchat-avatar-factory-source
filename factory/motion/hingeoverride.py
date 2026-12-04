"""Point the driver at a hinge NOBODY MEASURED, on purpose, once.

WHY THIS EXISTS. `docs/r14/ZYVRAX-AXIS-OBJECTIVE.md` pre-registered a
refutable prediction: driving the thumb about
`(0.619696, -0.043028, -0.783661)` in the palm frame should make
`thumb_pinch_gap_mm` read 46.13 +/- 0.2 mm. That number is the lane's
central quantity and it is an EXTRAPOLATION — the model is validated on
the declared axis and on the brute cardinal, where Blender numbers
exist, and the pinch-optimal axis is outside that validated pair. One
probe run confirms it or refutes it.

It could not be run. `hand_sweep.measure_bend_toward` asks the anatomy
contract for the hinge, and the contract declares a DERIVATION — a
target point, a pivot, a reach, `elect_closing_axis` — and no
components and no sign, on purpose. There is no shape in it for a
literal vector, so there was nowhere to put one, and a prediction that
cannot be run is unfalsifiable.

WHAT THIS IS NOT. It is not a way to author a rig. The whole reason the
contract declares a derivation is that a hinge typed by hand is a hinge
nobody measured, and a rig driven by one is a rig whose motion no
instrument can account for. So this module is built to be USELESS BY
ACCIDENT:

  * every override is keyword-only at every call site;
  * every override carries a non-empty `provenance` string, because an
    override with no provenance IS a number somebody typed;
  * every override validates as a unit vector of exactly three finite
    components against an orthonormal palm frame, and raises otherwise;
  * every bend record it produces carries `basis` = "override:palm-frame"
    and a whole `override` block saying `contract_measurement: false`,
    and `accept()` refuses any record that does not;
  * a run that used one is SELF-IDENTIFYING in its own output, so no
    reader can mistake it for a contract measurement.

THE FRAME IS THE PART THAT GOES WRONG. The prediction's vector is in
the PALM FRAME (F, S, N) that `factory.motion.hand.palm_frame` builds;
the driver works in each bone's own rest frame. Both conversions are
here and neither is re-implemented: the palm frame comes in as measured,
and the resolve into bone-local reuses `digit_axis`'s own transpose.

A ROTATION AXIS IS A PSEUDO-VECTOR. `reflect_S(axis_Right) == -axis_Left`,
so the Right hand's palm components are `(-F, +S, -N)` of the Left's and
NOT the componentwise mirror, which is wrong by a whole rotation sense.
`factory.handref.frames.mirror_pseudo` already owns that relation and is
reused rather than restated. This module NEVER derives one side from the
other: `mirror_residual_deg` REPORTS the disagreement between two
independently supplied sides and nothing here consumes it.

PURE. No `bpy`, no `mathutils`, no Blender types — so every refusal in
here can be driven to failure on the host, which is the point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from factory.handref import frames as fr
from factory.motion import digit_axis as da

#: The `basis` a bend record carries when its hinge was supplied rather
#: than derived. `accept()` refuses anything else, so this string is the
#: single mechanical marker of an overridden measurement.
BASIS = "override:palm-frame"

#: The `source` such a record carries. `_declared_bend` writes
#: "contract:<key>" and `measure_bend_toward`'s search writes nothing;
#: this can never collide with either.
SOURCE = "override:explicit-palm-frame-axis"

#: The `objective` string, written so a human skimming a report sees it.
OBJECTIVE = ("EXPLICIT AXIS OVERRIDE - the hinge was SUPPLIED, not "
             "measured, and this is NOT a contract measurement")

#: Top-level classification stamped on a probe report.
CONTRACT_MEASUREMENT = "contract"
OVERRIDDEN_MEASUREMENT = "OVERRIDDEN-NOT-A-CONTRACT-MEASUREMENT"

#: A supplied axis must be a unit vector to here. Tighter than the
#: 1e-6 the palm frame is checked to, because the components are typed
#: by a human and a typo is never this small.
UNIT_TOLERANCE = 1.0e-6

#: How far from orthonormal the measured palm frame may be. It comes out
#: of `hand.palm_frame` rounded to 9 decimal places on the way through a
#: report, so it is not exact and must not be required to be.
FRAME_TOLERANCE = 1.0e-6

_AXIS_NAMES = ("F", "S", "N")


class HingeOverrideError(ValueError):
    """A supplied hinge that cannot be driven, and why."""


# ---------------------------------------------------------------------
# The override itself
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class HingeOverride:
    """One supplied hinge: which hand, which digit, and who said so.

    `components` are in the PALM FRAME (F, S, N) of
    `factory.motion.hand.palm_frame`, measured on the SAME side. They
    are never carried across sides; see the module docstring.
    """

    side: str
    digit: str
    components: tuple
    provenance: str

    def __post_init__(self):
        if not isinstance(self.side, str) or not self.side.strip():
            raise HingeOverrideError("an override needs a side")
        if not isinstance(self.digit, str) or not self.digit.strip():
            raise HingeOverrideError("an override needs a digit")
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise HingeOverrideError(
                f"{self.side}{self.digit}: an override with no provenance "
                "is a number somebody typed; name where this axis came "
                "from or do not drive it")
        object.__setattr__(self, "components",
                           validate_components(self.components,
                                               f"{self.side}{self.digit}"))

    @property
    def key(self) -> tuple:
        return (self.side, self.digit)

    def label(self) -> str:
        f, s, n = self.components
        return (f"{self.side}{self.digit} = ({f:.6f}, {s:.6f}, {n:.6f}) "
                f"palm(F,S,N) [{self.provenance}]")


def validate_components(components, what: str = "override") -> tuple:
    """Exactly three finite floats, unit to `UNIT_TOLERANCE`.

    A wrong-length input and a non-unit input are separate refusals with
    separate messages, because they are separate mistakes: the first is
    a malformed call and the second is an axis somebody scaled.
    """
    try:
        values = list(components)
    except TypeError as exc:                              # noqa: BLE001
        raise HingeOverrideError(
            f"{what}: an override axis must be three numbers, "
            f"got {components!r}") from exc
    if len(values) != 3:
        raise HingeOverrideError(
            f"{what}: an override axis has exactly three palm-frame "
            f"components (F, S, N), got {len(values)}: {components!r}")
    out = []
    for name, value in zip(_AXIS_NAMES, values):
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise HingeOverrideError(
                f"{what}: palm component {name} is not a number: "
                f"{value!r}") from exc
        if not math.isfinite(number):
            raise HingeOverrideError(
                f"{what}: palm component {name} is not finite: {value!r}")
        out.append(number)
    norm = math.sqrt(sum(v * v for v in out))
    if abs(norm - 1.0) > UNIT_TOLERANCE:
        raise HingeOverrideError(
            f"{what}: an override axis must be a UNIT vector in the palm "
            f"frame; |({out[0]}, {out[1]}, {out[2]})| = {norm!r}, which is "
            f"{abs(norm - 1.0)!r} away from 1. A hinge is a direction and "
            "a scaled one hides a typo")
    return tuple(out)


def parse(text: str, provenance: str) -> HingeOverride:
    """`Side:Digit=f,s,n` -> a `HingeOverride`.

    One spelling, no defaults: no side is assumed, no digit is assumed,
    and there is no form of this string that overrides both hands.
    """
    if not isinstance(text, str):
        raise HingeOverrideError(
            f"an override spec must be a string, got {text!r}")
    head, sep, tail = text.partition("=")
    if not sep:
        raise HingeOverrideError(
            f"{text!r}: an override spec is Side:Digit=F,S,N")
    side, colon, digit = head.strip().partition(":")
    if not colon:
        raise HingeOverrideError(
            f"{text!r}: an override spec is Side:Digit=F,S,N; "
            f"{head.strip()!r} names no side and digit")
    parts = [p for p in tail.replace(" ", "").split(",") if p != ""]
    return HingeOverride(side=side.strip(), digit=digit.strip(),
                         components=parts, provenance=provenance)


def parse_all(specs: Sequence[str], provenance: str) -> dict:
    """Parse a whole `--hinge-override` list into `{(side, digit): ov}`.

    A duplicated (side, digit) is REFUSED rather than last-one-wins: two
    axes for one digit means the caller does not know which one it is
    driving, and silently picking is how the wrong number ships.
    """
    out: dict = {}
    for spec in specs or ():
        override = parse(spec, provenance)
        if override.key in out:
            raise HingeOverrideError(
                f"{override.side}{override.digit}: two overrides name the "
                "same digit on the same side; one of them is not being "
                "driven and nothing here will tell you which")
        out[override.key] = override
    return out


# ---------------------------------------------------------------------
# The frame, which is where this goes wrong
# ---------------------------------------------------------------------

def palm_basis(frame: Mapping) -> tuple:
    """(F, S, N) out of a `hand.palm_frame` result, checked orthonormal.

    Checked and not assumed: the whole conversion below is a change of
    basis, and a basis that is not orthonormal turns a unit hinge into a
    different direction of a different length without raising anything.
    """
    basis = []
    for name in _AXIS_NAMES:
        if name not in frame:
            raise HingeOverrideError(
                f"the palm frame carries no {name} axis; "
                f"got keys {sorted(frame)!r}")
        vector = tuple(float(v) for v in frame[name])
        if len(vector) != 3:
            raise HingeOverrideError(
                f"palm frame axis {name} is not a 3-vector: {frame[name]!r}")
        norm = math.sqrt(sum(v * v for v in vector))
        if abs(norm - 1.0) > FRAME_TOLERANCE:
            raise HingeOverrideError(
                f"palm frame axis {name} is not a unit vector "
                f"(|{name}| = {norm!r})")
        basis.append(vector)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        d = sum(a * b for a, b in zip(basis[i], basis[j]))
        if abs(d) > FRAME_TOLERANCE:
            raise HingeOverrideError(
                f"palm frame axes {_AXIS_NAMES[i]} and {_AXIS_NAMES[j]} are "
                f"not orthogonal (dot = {d!r}); this frame cannot carry a "
                "palm-frame axis into armature space")
    return tuple(basis)


def to_armature(components, frame: Mapping) -> tuple:
    """Palm components -> the same direction in ARMATURE space.

    `hand.palm_frame` is built from `bone.head_local` / `tail_local` and
    from directions between them, so F, S and N are ARMATURE-space
    vectors and this sum lands in armature space — the same space
    `digit_axis.elect_closing_axis` reports `axis` in, and the space
    `_resolve_local` transposes out of. Nothing here is world space.
    """
    f, s, n = validate_components(components)
    F, S, N = palm_basis(frame)
    axis = tuple(f * F[i] + s * S[i] + n * N[i] for i in range(3))
    return da.unit(axis)


def to_palm(vector, frame: Mapping) -> tuple:
    """The inverse of :func:`to_armature`, for round-tripping a report.

    An orthonormal basis inverts by projection, which is why
    :func:`palm_basis` insists on orthonormality rather than reporting it.
    """
    F, S, N = palm_basis(frame)
    v = da.unit(tuple(float(x) for x in vector))
    return tuple(sum(a * b for a, b in zip(v, axis)) for axis in (F, S, N))


def mirror_residual_deg(left_components, right_components) -> float:
    """How far a supplied Right axis is from the Left's pseudo-mirror.

    REPORTED, NEVER APPLIED. Nothing in this module derives one side
    from the other — an asymmetric rig is a real thing and this number
    would quietly hide it. It exists so a run that supplies both sides
    can say in its own output whether they agree, and
    `factory.handref.frames.mirror_pseudo` already owns the relation.
    """
    left = validate_components(left_components, "left override")
    right = validate_components(right_components, "right override")
    return fr.angle_between_deg(fr.mirror_pseudo(left), right)


# ---------------------------------------------------------------------
# The bend record the posers drive
# ---------------------------------------------------------------------

def bend_record(override: HingeOverride, frame: Mapping, chain) -> dict:
    """The same shape `_declared_bend` returns, marked as an override.

    `axis_local` is THE AUTHORITY — `hand_sweep._drive` reads it and
    turns the bone about that free direction as an axis-angle
    quaternion. It is produced by exactly the transpose
    `digit_axis._resolve_local` uses, so an overridden digit and a
    declared one are driven by identical machinery and only the
    provenance differs.

    `cardinal` and `sign` are a REPORT of the nearest local cardinal,
    the way `ClosingAxis` describes them. Nothing drives them, and
    `cardinal_error_deg` says how wrong driving them would have been.

    THE SIGN IS ALREADY IN THE VECTOR, and unlike the declared path
    nothing re-orients it here: `digit_axis._oriented_toward` picks the
    sense that CLOSES toward a target, and re-deriving that would
    silently flip a supplied axis into the one the caller did not ask
    for. A supplied hinge is driven exactly as supplied.
    """
    if not isinstance(override, HingeOverride):
        raise HingeOverrideError(
            f"bend_record needs a HingeOverride, got {type(override).__name__}")
    axis = to_armature(override.components, frame)
    local = {bone.name: da.mat_apply(da.mat_transpose(bone.frame), axis)
             for bone in chain.bones}
    if not local:
        raise HingeOverrideError(
            f"{override.side}{override.digit}: the rest chain carries no "
            "bones, so there is nothing to drive")
    cardinal, sign, error = da._nearest_cardinal(local[chain.proximal.name])
    F, S, N = palm_basis(frame)
    return {
        "axis": cardinal,
        "sign": sign,
        "axis_local": {name: tuple(vec) for name, vec in local.items()},
        "axis_world": tuple(axis),
        "basis": BASIS,
        "cardinal_error_deg": round(error, 6),
        "source": SOURCE,
        "objective": OBJECTIVE,
        "override": {
            "contract_measurement": False,
            "is_override": True,
            "side": override.side,
            "digit": override.digit,
            "palm_components": list(override.components),
            "palm_component_names": list(_AXIS_NAMES),
            "palm_frame_armature": {"F": list(F), "S": list(S), "N": list(N)},
            "axis_armature": list(axis),
            "provenance": override.provenance,
            "produced_by": "factory/motion/hingeoverride.py",
            "warning": OBJECTIVE,
        },
    }


def is_override(bend) -> bool:
    """Whether a bend record was SUPPLIED rather than measured."""
    if not isinstance(bend, dict):
        return False
    block = bend.get("override")
    return (bend.get("basis") == BASIS and isinstance(block, dict)
            and block.get("is_override") is True
            and block.get("contract_measurement") is False)


def accept(bend, side: str, digit: str) -> dict:
    """The boundary guard: a record may only be driven as an override if
    it SAYS it is one, for this exact side and digit.

    This is the check that makes the override impossible to reach by
    accident. A caller that passes an ordinary measured bend into an
    override parameter is refused rather than obeyed, so the one thing
    this module must never do — quietly become the default — cannot
    happen through a mistyped keyword.
    """
    if not is_override(bend):
        raise HingeOverrideError(
            f"{side}{digit}: a hinge override must be a record produced by "
            f"hingeoverride.bend_record (basis {BASIS!r} and a self-"
            "identifying override block); this record does not identify "
            "itself as an override and driving it would certify a hinge as "
            "a contract measurement")
    block = bend["override"]
    if block.get("side") != side or block.get("digit") != digit:
        raise HingeOverrideError(
            f"{side}{digit}: this override was built for "
            f"{block.get('side')}{block.get('digit')}. An axis is a "
            "pseudo-vector and this campaign has already shipped one "
            "mirrored the wrong way; derive each side independently")
    return bend


def summarise(overrides: Mapping) -> dict:
    """The top-level stamp for a report that used (or did not use) these.

    Always present, both ways round. A field that only appears when
    something went unusual is a field a reader learns to not look for.
    """
    items = sorted(overrides.values(),
                   key=lambda o: (o.side, o.digit)) if overrides else []
    return {
        "measurement_class": (OVERRIDDEN_MEASUREMENT if items
                              else CONTRACT_MEASUREMENT),
        "hinge_override_count": len(items),
        "hinge_overrides": [
            {
                "side": o.side,
                "digit": o.digit,
                "palm_components": list(o.components),
                "palm_component_names": list(_AXIS_NAMES),
                "provenance": o.provenance,
            }
            for o in items
        ],
        "hinge_override_note": (
            OBJECTIVE if items else
            "no hinge override was supplied; every axis in this report was "
            "derived from the anatomy contract or measured on the rig"),
    }
