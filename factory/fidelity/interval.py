"""Outward-rounded IEEE-754 interval arithmetic, with no fitted epsilon.

WHY THIS EXISTS RATHER THAN A TOLERANCE CONSTANT. An import certificate
has to answer "could this destination coordinate have come from that
source coordinate through the declared transform?" -- and the honest
answer depends on rounding the importer performed in a specific format,
in a specific order. Every previous attempt in this repository answered
it with a number somebody chose: `1e-5`, `0.05 mm`, `1e-6`. A chosen
number is a threshold, and a threshold that nobody derived is exactly
the thing the fidelity spine exists to refuse.

So this module computes the arithmetic EXACTLY, in `fractions.Fraction`,
and then rounds the exact result OUTWARD into the format the importer
actually used. There is no epsilon anywhere in this file. An interval
that contains the destination value is a proof; one that does not is a
refusal, and neither verdict has a tunable knob behind it.

THE TWO ROUNDINGS ARE NOT THE SAME. `float()` and `numpy.float32()`
round to NEAREST. Interval arithmetic needs DIRECTED rounding -- the low
endpoint toward minus infinity, the high endpoint toward plus infinity --
because rounding an endpoint the wrong way shrinks the interval, and a
shrunk interval turns a faithful import into a refusal or, far worse,
turns an unfaithful one into a pass. `_round_down` and `_round_up`
therefore take the nearest value and then CORRECT it against the exact
rational, which also disposes of the double-rounding hazard in
Fraction -> float64 -> float32.

SUBNORMALS AND UNDERFLOW ARE CARRIED, NOT ASSUMED AWAY. `math.nextafter`
and `numpy.nextafter` step correctly through the subnormal range and
into zero, so the endpoints stay right there; what a reader cannot see
from the endpoints alone is that the format has stopped being able to
tell the result from zero. `Interval.underflowed` records exactly that
-- the ROUNDED interval admits zero while the EXACT value is strictly
signed -- and `Interval.subnormal` records that an endpoint sits below
the smallest normal magnitude. Both travel in the certificate.

The first version of this module defined `underflowed` as "a nonzero
exact result rounded to [0, 0]", which its own test proved is
unreachable: directed rounding sends a positive exact value UP to the
smallest subnormal, never down to zero, so the flag could never fire.
A field that can never fire is worse than no field, because a reader
takes its absence as evidence. The definition above is the reachable
one and the test names the case.

Pure: stdlib and `numpy` only. No `bpy`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from factory.fidelity.identity import FidelityRefused

#: The two binary formats the glTF import path actually uses. A format
#: this module does not know is REFUSED rather than approximated by the
#: nearest one it does know.
F32 = "binary32"
F64 = "binary64"
FORMATS = (F32, F64)

#: Smallest positive NORMAL magnitude per format. Below it the format is
#: subnormal and has fewer significant bits than its name suggests.
_MIN_NORMAL = {
    F32: float(np.finfo(np.float32).tiny),
    F64: float(np.finfo(np.float64).tiny),
}

_MAX_FINITE = {
    F32: float(np.finfo(np.float32).max),
    F64: float(np.finfo(np.float64).max),
}

#: The correction loops below move at most one representable step in
#: practice, and two if a double rounding went the long way. A cap turns
#: any future surprise into a refusal instead of a hang.
_CORRECTION_CAP = 4


def _check_format(fmt: str) -> str:
    if fmt not in FORMATS:
        raise FidelityRefused(
            "unknown binary format %r: this module refuses to approximate an "
            "unknown format with a known one, because the whole point of the "
            "interval is that its width came from the real one. Known: %s"
            % (fmt, ", ".join(FORMATS)))
    return fmt


def _nearest(x: Fraction, fmt: str) -> float:
    """Round-to-nearest, as the language does it. Corrected afterwards."""
    as64 = float(x)  # Fraction.__float__ is correctly rounded in binary64
    if fmt == F64:
        return as64
    return float(np.float32(as64))


def _next_up(value: float, fmt: str) -> float:
    if fmt == F64:
        return math.nextafter(value, math.inf)
    return float(np.nextafter(np.float32(value), np.float32(np.inf)))


def _next_down(value: float, fmt: str) -> float:
    if fmt == F64:
        return math.nextafter(value, -math.inf)
    return float(np.nextafter(np.float32(value), np.float32(-np.inf)))


def _exact(value: float) -> Fraction:
    if not math.isfinite(value):
        raise FidelityRefused(
            "a non-finite endpoint (%r) reached exact arithmetic. An interval "
            "that has run to infinity has stopped bounding anything, so it is "
            "refused rather than propagated as if it were a measurement."
            % value)
    return Fraction(value)


def _round_down(x: Fraction, fmt: str) -> float:
    """The largest representable value <= x, exactly."""
    candidate = _nearest(x, fmt)
    if not math.isfinite(candidate):
        if candidate > 0:
            return _MAX_FINITE[fmt] if _exact(_MAX_FINITE[fmt]) <= x \
                else _round_down(x, fmt)
        raise FidelityRefused(
            "the exact value %s is below every representable %s value; the "
            "interval has overflowed and cannot bound anything" % (x, fmt))
    for _ in range(_CORRECTION_CAP):
        if _exact(candidate) > x:
            candidate = _next_down(candidate, fmt)
            continue
        stepped = _next_up(candidate, fmt)
        if math.isfinite(stepped) and _exact(stepped) <= x:
            candidate = stepped
            continue
        return candidate
    raise FidelityRefused(
        "directed rounding toward minus infinity did not settle within %d "
        "steps for %s in %s. Rather than return an endpoint that may be on "
        "the wrong side, this refuses." % (_CORRECTION_CAP, x, fmt))


def _round_up(x: Fraction, fmt: str) -> float:
    """The smallest representable value >= x, exactly."""
    candidate = _nearest(x, fmt)
    if not math.isfinite(candidate):
        if candidate < 0:
            return -_MAX_FINITE[fmt]
        raise FidelityRefused(
            "the exact value %s is above every representable %s value; the "
            "interval has overflowed and cannot bound anything" % (x, fmt))
    for _ in range(_CORRECTION_CAP):
        if _exact(candidate) < x:
            candidate = _next_up(candidate, fmt)
            continue
        stepped = _next_down(candidate, fmt)
        if math.isfinite(stepped) and _exact(stepped) >= x:
            candidate = stepped
            continue
        return candidate
    raise FidelityRefused(
        "directed rounding toward plus infinity did not settle within %d "
        "steps for %s in %s. Rather than return an endpoint that may be on "
        "the wrong side, this refuses." % (_CORRECTION_CAP, x, fmt))


def _underflowed(exact_values, lo: float, hi: float) -> bool:
    """Has the format stopped being able to tell this from zero?

    NOT "did a nonzero result round to zero" -- directed rounding sends a
    positive exact value UP to the smallest subnormal, never down to
    zero, so that condition is unreachable and a flag that can never fire
    is worse than no flag at all. The reachable and useful fact is that
    the ROUNDED interval admits zero while every EXACT value it came from
    was strictly on one side of it: the bound is then true but it can no
    longer support any claim that the quantity is nonzero.
    """
    if not (lo <= 0.0 <= hi):
        return False
    values = list(exact_values)
    return all(v > 0 for v in values) or all(v < 0 for v in values)


def _is_subnormal(value: float, fmt: str) -> bool:
    return value != 0.0 and abs(value) < _MIN_NORMAL[fmt]


@dataclass(frozen=True)
class Interval:
    """A closed interval of exactly representable endpoints in one format.

    `lo` and `hi` are always values of `fmt`. `underflowed` says a
    nonzero exact result was rounded to zero somewhere upstream, and
    `subnormal` says an endpoint sits below the format's smallest normal
    magnitude -- two facts that the endpoints alone do not show and that
    a reader of the certificate would otherwise have to assume away.
    """

    lo: float
    hi: float
    fmt: str = F64
    underflowed: bool = False
    subnormal: bool = field(default=False)

    def __post_init__(self):
        _check_format(self.fmt)
        if not (math.isfinite(self.lo) and math.isfinite(self.hi)):
            raise FidelityRefused(
                "an interval endpoint is not finite (%r, %r): an unbounded "
                "interval proves nothing and is refused rather than carried"
                % (self.lo, self.hi))
        if self.lo > self.hi:
            raise FidelityRefused(
                "inverted interval [%r, %r]: the low endpoint is above the "
                "high one, which means a rounding went the wrong way"
                % (self.lo, self.hi))
        object.__setattr__(self, "subnormal", bool(
            self.subnormal or _is_subnormal(self.lo, self.fmt)
            or _is_subnormal(self.hi, self.fmt)))

    # -- construction --------------------------------------------------

    @classmethod
    def exact(cls, value, fmt: str = F64) -> "Interval":
        """A point interval on a value the format already represents."""
        _check_format(fmt)
        as_float = float(value)
        if not math.isfinite(as_float):
            raise FidelityRefused(
                "cannot build an interval on the non-finite value %r" % value)
        if fmt == F32 and float(np.float32(as_float)) != as_float:
            raise FidelityRefused(
                "%r is not exactly representable in %s, so a point interval "
                "on it would assert a precision the format does not have. "
                "Use Interval.enclosing() and say so." % (as_float, fmt))
        return cls(as_float, as_float, fmt)

    @classmethod
    def enclosing(cls, value, fmt: str = F64) -> "Interval":
        """The tightest interval of `fmt` that certainly contains `value`."""
        _check_format(fmt)
        exact = value if isinstance(value, Fraction) else _exact(float(value))
        lo = _round_down(exact, fmt)
        hi = _round_up(exact, fmt)
        return cls(lo, hi, fmt, underflowed=_underflowed((exact,), lo, hi))

    # -- arithmetic ----------------------------------------------------

    def _combine(self, other: "Interval", values, fmt: str | None) -> "Interval":
        fmt = _check_format(fmt or self.fmt)
        lo = _round_down(min(values), fmt)
        hi = _round_up(max(values), fmt)
        return Interval(
            lo, hi, fmt,
            underflowed=(self.underflowed or other.underflowed
                         or _underflowed(values, lo, hi)),
            subnormal=(self.subnormal or other.subnormal))

    def add(self, other: "Interval", fmt: str | None = None) -> "Interval":
        a, b = _exact(self.lo), _exact(self.hi)
        c, d = _exact(other.lo), _exact(other.hi)
        return self._combine(other, (a + c, b + d), fmt)

    def sub(self, other: "Interval", fmt: str | None = None) -> "Interval":
        a, b = _exact(self.lo), _exact(self.hi)
        c, d = _exact(other.lo), _exact(other.hi)
        return self._combine(other, (a - d, b - c), fmt)

    def mul(self, other: "Interval", fmt: str | None = None) -> "Interval":
        a, b = _exact(self.lo), _exact(self.hi)
        c, d = _exact(other.lo), _exact(other.hi)
        products = (a * c, a * d, b * c, b * d)
        return self._combine(other, products, fmt)

    def div(self, other: "Interval", fmt: str | None = None) -> "Interval":
        c, d = _exact(other.lo), _exact(other.hi)
        if c <= 0 <= d:
            raise FidelityRefused(
                "division by an interval that contains zero ([%r, %r]): the "
                "result is unbounded, and an unbounded interval cannot bound "
                "anything. This refuses rather than clamping."
                % (other.lo, other.hi))
        a, b = _exact(self.lo), _exact(self.hi)
        quotients = (a / c, a / d, b / c, b / d)
        return self._combine(other, quotients, fmt)

    def neg(self) -> "Interval":
        return Interval(-self.hi, -self.lo, self.fmt,
                        underflowed=self.underflowed,
                        subnormal=self.subnormal)

    def to_format(self, fmt: str) -> "Interval":
        """Cast, rounding OUTWARD. A cast is a primitive op like any other."""
        fmt = _check_format(fmt)
        if fmt == self.fmt:
            return self
        exact_lo, exact_hi = _exact(self.lo), _exact(self.hi)
        lo = _round_down(exact_lo, fmt)
        hi = _round_up(exact_hi, fmt)
        return Interval(lo, hi, fmt,
                        underflowed=(self.underflowed
                                     or _underflowed((exact_lo, exact_hi),
                                                     lo, hi)),
                        subnormal=self.subnormal)

    # -- reading -------------------------------------------------------

    def contains(self, value) -> bool:
        as_float = float(value)
        if not math.isfinite(as_float):
            return False
        return self.lo <= as_float <= self.hi

    @property
    def width(self) -> float:
        return _round_up(_exact(self.hi) - _exact(self.lo), F64)

    def to_dict(self) -> dict:
        return {
            "lo": self.lo,
            "hi": self.hi,
            "format": self.fmt,
            "width": self.width,
            "underflowed": self.underflowed,
            "subnormal": self.subnormal,
            "what_the_width_is_not": (
                "not a tolerance and not an epsilon. It is the exact "
                "consequence of the declared operation chain in %s; nothing "
                "in this repository may widen it to make a candidate pass."
                % self.fmt),
        }


def interval_from_bounds(lo, hi, fmt: str = F64) -> Interval:
    """Build from two already-representable endpoints, checked."""
    return Interval(float(lo), float(hi), _check_format(fmt))
