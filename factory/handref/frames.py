"""Anatomical frames, and the one sign that a mirror keeps getting wrong.

THE PROBLEM THIS SOLVES. ``factory.motion.hand.palm_frame`` returns a
frame (F, S, N) that is always RIGHT-HANDED in armature space: F is the
mean finger direction, S runs across the knuckle row, N = F x S, and
when the wrist falls on the wrong side of N the function flips BOTH S
and N -- which preserves the handedness, because F x (-S) = -(F x S).

Measured on ``tests/fixtures/motion/zyvrax-thumb-pinch-geometry-8.4.0.json``
(the 8.4.0-pc-thumb-flesh / f2-tight candidate), both sides come back
with determinant +1.000000000 to nine places. So both palm frames are
right-handed, and neither is "the mirror" of the other in the naive
sense.

WHAT THAT COSTS, and it is not a rounding error. A hand is CHIRAL. The
anatomical triple (distal, radial, volar) is right-handed on one hand
and left-handed on the other; that is what having two hands means. A
frame construction that is right-handed on BOTH sides therefore cannot
keep the same anatomical meaning for all three of its axes, and on this
rig it is S that pays:

    Left   Index proximal head at S = -37.338, Little at S = +36.903
    Right  Index proximal head at S = +37.338, Little at S = -36.903

so **+S points toward the LITTLE finger on the Left and toward the
INDEX on the Right.** F (distal) and N (volar, confirmed by O1 being
+32 deg on both sides) keep their meaning; S inverts. That is forced by
the construction, not a defect in it -- but it means a palm-frame S
component compared between sides is comparing two different anatomical
directions, and it is why the campaign's mirror rule has the shape it
has.

THE RULE, DERIVED RATHER THAN ASSERTED. Give each frame a chirality
``chi``: +1 when (distal, radial, volar) is right-handed in space, -1
when it is left-handed. On this rig ``chi`` equals the measured radial
sign of S, so Right is +1 and Left is -1. Carrying an axis from one
frame to the other means (a) re-signing the components by the two
frames' semantic signs and (b) -- for a PSEUDO-vector such as a
rotation axis -- multiplying by ``chi_source * chi_target``. For
Zyvrax's own two sides that composition collapses to

    axis_Left == (-a, +b, -c)   given   axis_Right == (a, b, c)

which is exactly ``reflect_S(axis_Right) == -axis_Left``, the rule
``tests/unit/motion/test_hinge_screen.py`` already asserts. The rule is
not an extra convention bolted on; it is what the chirality bookkeeping
produces. A COMPONENTWISE MIRROR -- copying (a, -b, c) across and
calling it done -- drops the pseudo-vector sign and is wrong by exactly
180 degrees of rotation sense.

WHY THIS REFUSES MORE THAN IT CONVERTS. A frame is only usable if its
axis SEMANTICS are declared: which direction is distal, which is radial,
which is volar, and therefore what its chirality is. Zyvrax's frames are
measurable, so they are measured. The external reference model's frame
is NOT declared anywhere in this repository -- see
``contracts/hand-reference/thumb-axis-seed.json`` -- so
:func:`transform_axis` raises :class:`UndeclaredFrame` rather than
guessing a convention. A guessed convention is a sign error that passes
every test written by the person who guessed it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

Vec = tuple[float, float, float]

#: The three anatomical directions a hand frame must be able to name.
#: Order matters: (distal, radial, volar) is the triple whose handedness
#: IS the chirality of the hand.
ANATOMICAL_AXES = ("distal", "radial", "volar")


class UndeclaredFrame(ValueError):
    """A frame was used before its axis semantics were declared.

    Raised rather than defaulted. The whole point of this module is that
    a frame convention which is assumed instead of recorded produces a
    sign error nobody can see afterwards.
    """


def _unit(v: Sequence[float]) -> Vec:
    n = math.sqrt(sum(float(x) * float(x) for x in v))
    if n <= 0.0:
        raise ValueError("cannot normalise a zero-length vector")
    return (float(v[0]) / n, float(v[1]) / n, float(v[2]) / n)


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(float(x) * float(y) for x, y in zip(a, b))


def _cross(a: Sequence[float], b: Sequence[float]) -> Vec:
    return (float(a[1]) * float(b[2]) - float(a[2]) * float(b[1]),
            float(a[2]) * float(b[0]) - float(a[0]) * float(b[2]),
            float(a[0]) * float(b[1]) - float(a[1]) * float(b[0]))


def angle_between_deg(a: Sequence[float], b: Sequence[float]) -> float:
    """Ordinary angle between two directions, in degrees."""
    return math.degrees(math.acos(
        max(-1.0, min(1.0, _dot(_unit(a), _unit(b))))))


def axial_angle_deg(a: Sequence[float], b: Sequence[float]) -> float:
    """Angle between two AXES, folded to [0, 90].

    An unsigned rotation axis and its negation describe the same line.
    Use this only where the sign genuinely carries no meaning; a curl
    axis's sign chooses the direction of travel, so
    :func:`angle_between_deg` is the right instrument there.
    """
    d = abs(_dot(_unit(a), _unit(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, d))))


# ---------------------------------------------------------------------
# A hand frame with declared, measured semantics
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class HandFrame:
    """One hand's orthonormal frame, with what each axis MEANS.

    ``columns`` are (F, S, N) as unit vectors in whatever space they were
    measured in -- armature space for Zyvrax. ``radial_sign`` and
    ``volar_sign`` are +1/-1 and say which way the anatomical direction
    points along S and N; ``distal_sign`` does the same for F. They are
    MEASURED, never assumed: see :func:`frame_from_fixture`.

    ``provenance`` is required and must say what was measured, on what,
    by whom. A frame that cannot say where it came from is the thing
    this pack exists to refuse.
    """

    name: str
    side: str
    columns: tuple[Vec, Vec, Vec]
    distal_sign: int = 1
    radial_sign: int = 0        # 0 == UNDECLARED, and that is fatal on use
    volar_sign: int = 1
    provenance: str = ""

    def __post_init__(self) -> None:
        if len(self.columns) != 3:
            raise ValueError(f"{self.name}: a frame has three columns")
        for sign, axis in ((self.distal_sign, "distal"),
                           (self.radial_sign, "radial"),
                           (self.volar_sign, "volar")):
            if sign not in (-1, 0, 1):
                raise ValueError(
                    f"{self.name}: {axis}_sign must be -1, 0 or +1")
        if not self.provenance:
            raise ValueError(
                f"{self.name}: a frame without provenance is a digit, not a "
                f"measurement")

    # -- geometry of the frame itself ---------------------------------

    @property
    def determinant(self) -> float:
        """+1 for a right-handed (F, S, N); -1 for left-handed.

        Measured, and worth measuring: ``palm_frame`` flips S and N
        together, which LOOKS like a handedness change and is not one.
        """
        f, s, n = self.columns
        return _dot(f, _cross(s, n))

    def orthonormality_error(self) -> float:
        """Worst deviation from orthonormal, as a plain number."""
        worst = 0.0
        for i, a in enumerate(self.columns):
            worst = max(worst, abs(math.sqrt(_dot(a, a)) - 1.0))
            for b in self.columns[i + 1:]:
                worst = max(worst, abs(_dot(a, b)))
        return worst

    # -- the semantics ------------------------------------------------

    @property
    def declared(self) -> bool:
        return self.radial_sign in (-1, 1)

    @property
    def chirality(self) -> int:
        """Handedness of the anatomical triple (distal, radial, volar).

        +1 = right-handed in space, -1 = left-handed. It is the
        handedness of (F, S, N) times the three semantic signs, so for a
        right-handed frame on this rig it equals ``radial_sign``.
        """
        if not self.declared:
            raise UndeclaredFrame(
                f"{self.name}: radial_sign is UNDECLARED, so the chirality "
                f"of this frame is unknown and no axis may be carried "
                f"through it")
        handed = 1 if self.determinant > 0.0 else -1
        return handed * self.distal_sign * self.radial_sign * self.volar_sign

    @property
    def semantic_signs(self) -> tuple[int, int, int]:
        """(distal, radial, volar) signs along (F, S, N)."""
        if not self.declared:
            raise UndeclaredFrame(f"{self.name}: radial_sign is UNDECLARED")
        return (self.distal_sign, self.radial_sign, self.volar_sign)

    def to_anatomical(self, components: Sequence[float]) -> Vec:
        """Frame components -> (distal, radial, volar) components."""
        sd, sr, sv = self.semantic_signs
        return (sd * float(components[0]),
                sr * float(components[1]),
                sv * float(components[2]))

    def from_anatomical(self, anatomical: Sequence[float]) -> Vec:
        """(distal, radial, volar) components -> frame components."""
        sd, sr, sv = self.semantic_signs
        return (sd * float(anatomical[0]),
                sr * float(anatomical[1]),
                sv * float(anatomical[2]))

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "side": self.side,
            "F": [round(x, 9) for x in self.columns[0]],
            "S": [round(x, 9) for x in self.columns[1]],
            "N": [round(x, 9) for x in self.columns[2]],
            "determinant": round(self.determinant, 9),
            "orthonormality_error": self.orthonormality_error(),
            "distal_sign": self.distal_sign,
            "radial_sign": self.radial_sign,
            "volar_sign": self.volar_sign,
            "chirality": self.chirality if self.declared else None,
            "declared": self.declared,
            "provenance": self.provenance,
        }


def undeclared_source_frame(name: str, why: str) -> HandFrame:
    """A placeholder frame that REFUSES to be used.

    It carries an identity basis so it can be printed and compared, and
    ``radial_sign = 0`` so :attr:`HandFrame.chirality` raises. This is
    what the external reference model gets until somebody records which
    hand it describes and which way its axes point.
    """
    return HandFrame(
        name=name, side="UNKNOWN",
        columns=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        radial_sign=0, provenance=why)


# ---------------------------------------------------------------------
# Measuring Zyvrax's own frames
# ---------------------------------------------------------------------

def frame_from_palm_bones(bones: dict, side: str,
                          provenance: str) -> HandFrame:
    """Build a declared frame by calling ``hand.palm_frame`` itself.

    REUSE, not a second implementation: the producer of (F, S, N) stays
    ``factory.motion.hand.palm_frame``. What this adds is the semantics,
    and it MEASURES them rather than assuming:

    * ``radial_sign`` from which of Index / Little sits at positive S;
    * ``volar_sign`` from the sign of the thumb metacarpal's component
      on N, which is O1 and is +32 deg on both sides of this candidate --
      a thumb that opposes leans toward the palm.
    """
    from factory.motion import hand as _hand

    frame = _hand.palm_frame(bones)
    F, S, N = tuple(frame["F"]), tuple(frame["S"]), tuple(frame["N"])
    origin = frame["knuckle_centroid"]

    def s_of(name: str) -> float:
        bone = bones.get(f"{side}{name}Proximal") or bones[f"{name}Proximal"]
        head = bone["head"]
        return _dot([h - o for h, o in zip(head, origin)], S)

    radial_sign = 1 if s_of("Index") > s_of("Little") else -1

    thumb = bones.get(f"{side}ThumbProximal") or bones.get("ThumbProximal")
    if thumb is None:
        raise ValueError(f"{side}: no ThumbProximal to measure volar_sign on")
    volar_sign = 1 if _dot(_unit(thumb["direction"]), N) >= 0.0 else -1

    return HandFrame(name=f"zyvrax-palm-{side.lower()}", side=side,
                     columns=(F, S, N), distal_sign=1,
                     radial_sign=radial_sign, volar_sign=volar_sign,
                     provenance=provenance)


def frame_from_fixture(doc: dict, side: str) -> HandFrame:
    """Zyvrax's palm frame for one side of a frozen probe document.

    The document's ``opposition.palm_frame`` block IS
    ``factory.motion.hand.palm_frame``'s output, written by
    ``blender_scripts/qa/thumb_pinch_geometry_probe.py`` through
    ``hand.measure_opposition``. The semantics are measured here from
    the same document's rest chain -- Index vs Little on S, thumb on N --
    so nothing is inherited by assumption.
    """
    side_doc = doc["sides"][side]
    pf = side_doc["opposition"]["palm_frame"]
    rows = side_doc["rest_chain_palm_mm"]
    index_s = float(rows["Index"][0]["head_palm"]["S"])
    little_s = float(rows["Little"][0]["head_palm"]["S"])
    radial_sign = 1 if index_s > little_s else -1
    o1 = float(side_doc["opposition"]["thumb_opposition_signed_deg"])
    volar_sign = 1 if o1 >= 0.0 else -1
    prov = doc.get("provenance", {})
    return HandFrame(
        name=f"zyvrax-palm-{side.lower()}", side=side,
        columns=(tuple(pf["F"]), tuple(pf["S"]), tuple(pf["N"])),
        distal_sign=1, radial_sign=radial_sign, volar_sign=volar_sign,
        provenance=(
            f"factory.motion.hand.palm_frame via "
            f"{prov.get('measured_by', 'the frozen probe')} on "
            f"{prov.get('generation', 'an unnamed generation')}; radial and "
            f"volar signs MEASURED from this document's own rest chain "
            f"(Index vs Little on S, thumb metacarpal on N)"))


# ---------------------------------------------------------------------
# The transform
# ---------------------------------------------------------------------

def axis_transform_matrix(source: HandFrame, target: HandFrame,
                          kind: str = "pseudo") -> tuple[Vec, Vec, Vec]:
    """The 3x3 that carries SOURCE frame components into TARGET's.

    Both frames must have declared semantics or this raises
    :class:`UndeclaredFrame`.

    ``kind`` is ``"pseudo"`` for a rotation axis, angular velocity or
    surface normal, and ``"true"`` for a position, displacement or bone
    direction. The two differ by exactly ``chi_source * chi_target``,
    which is -1 whenever the two frames describe opposite hands. Getting
    it wrong reverses the sense of the rotation and leaves the magnitude
    and the plane untouched, which is why it survives a plausibility
    check.

    The matrix is returned as three ROWS. It is diagonal because both
    frames are orthonormal AND each of their axes is a named anatomical
    direction; the brief's ``transpose(B_target) @ B_source`` is the
    same operation written in the enclosing space, and would be dense
    only because it mixes the frames' spatial orientations into a
    question that is purely about naming and sign.
    """
    if kind not in ("pseudo", "true"):
        raise ValueError(f"kind must be 'pseudo' or 'true', not {kind!r}")
    ss = source.semantic_signs
    ts = target.semantic_signs
    sign = 1
    if kind == "pseudo" and source.chirality != target.chirality:
        sign = -1
    diag = tuple(sign * ts[i] * ss[i] for i in range(3))
    return ((float(diag[0]), 0.0, 0.0),
            (0.0, float(diag[1]), 0.0),
            (0.0, 0.0, float(diag[2])))


def transform_axis(axis: Sequence[float], source: HandFrame,
                   target: HandFrame, kind: str = "pseudo") -> Vec:
    """Carry one axis from ``source``'s components into ``target``'s.

    The result is normalised, so a seed that was never a unit vector
    becomes one here -- and the caller is expected to have RECORDED that
    it was not, because a hand-typed approximation and a fitted axis do
    not carry the same authority.
    """
    m = axis_transform_matrix(source, target, kind)
    v = tuple(sum(m[i][j] * float(axis[j]) for j in range(3))
              for i in range(3))
    return _unit(v)


# ---------------------------------------------------------------------
# Mirrors, right and wrong
# ---------------------------------------------------------------------

def mirror_true(v: Sequence[float]) -> Vec:
    """Image of a TRUE vector under the palm-frame S-reflection."""
    return (float(v[0]), -float(v[1]), float(v[2]))


def mirror_pseudo(v: Sequence[float]) -> Vec:
    """Image of a PSEUDO-vector under the palm-frame S-reflection.

    This is the correct partner for a rotation axis, and it is what
    ``reflect_S(axis_Right) == -axis_Left`` says once the negation is
    moved to the other side of the equals.
    """
    return (-float(v[0]), float(v[1]), -float(v[2]))


def componentwise_mirror(v: Sequence[float]) -> Vec:
    """THE MISTAKE, named so a test can assert against it.

    Flipping the across-palm component and shipping the result treats a
    rotation axis as if it were a position. It is exactly
    :func:`mirror_true`, and for a rotation axis it differs from
    :func:`mirror_pseudo` by a whole sign.
    """
    return mirror_true(v)
