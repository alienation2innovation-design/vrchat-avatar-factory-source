"""Directed rounding, proved against exact rationals rather than assumed.

THE CLASS OF LIE THIS FILE PREVENTS. An interval that is one ulp too
NARROW does not look wrong. It looks like a tighter bound. It turns a
faithful import into a refusal (visible, annoying, survivable) or an
unfaithful one into a pass (invisible, and the thing the whole fidelity
spine exists to stop). Neither shows up in a smoke test, because the
arithmetic still runs and the numbers still look like numbers.

So every assertion here compares the computed endpoint against the EXACT
rational value, computed independently in `fractions.Fraction`, and
asserts containment plus tightness: the endpoint must bound the exact
value AND the next representable step inward must not. That second half
is what catches a bound that is merely generous, which would otherwise
pass every containment test while quietly admitting error nobody
measured.

Nothing here reads a path under `builds/`.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

from factory.fidelity.identity import FidelityRefused
from factory.fidelity.interval import (F32, F64, Interval, _round_down,
                                       _round_up)

TINY32 = float(np.finfo(np.float32).tiny)
SUBNORMAL32 = float(np.finfo(np.float32).smallest_subnormal)
MAX32 = float(np.finfo(np.float32).max)

#: The six operand classes the design names, as real values rather than
#: a comment. `cancellation` is the pair whose difference destroys every
#: significant bit -- historically where a "tolerance" is chosen.
OPERAND_CLASSES = {
    "negative": -3.5,
    "positive": 3.5,
    "zero": 0.0,
    "subnormal": SUBNORMAL32,
    "normal": 1.0,
    "cancellation": 1.0000001,
}


def _next_up(value, fmt):
    if fmt == F64:
        return math.nextafter(value, math.inf)
    return float(np.nextafter(np.float32(value), np.float32(np.inf)))


def _next_down(value, fmt):
    if fmt == F64:
        return math.nextafter(value, -math.inf)
    return float(np.nextafter(np.float32(value), np.float32(-np.inf)))


# --- directed rounding is exact, not nearly exact ----------------------

@pytest.mark.parametrize("fmt", [F32, F64])
@pytest.mark.parametrize("num,den", [
    (1, 3), (1, 10), (2, 7), (-1, 3), (-22, 7), (355, 113),
    (1, 1), (0, 1), (10 ** 20, 3), (1, 10 ** 20),
])
def test_round_down_is_the_largest_representable_at_or_below(fmt, num, den):
    x = Fraction(num, den)
    got = _round_down(x, fmt)
    assert Fraction(got) <= x, "round_down returned a value ABOVE the exact one"
    stepped = _next_up(got, fmt)
    assert Fraction(stepped) > x, (
        "round_down was not tight: %r is also <= the exact value, so the "
        "interval is wider than the format requires" % stepped)


@pytest.mark.parametrize("fmt", [F32, F64])
@pytest.mark.parametrize("num,den", [
    (1, 3), (1, 10), (2, 7), (-1, 3), (-22, 7), (355, 113),
    (1, 1), (0, 1), (10 ** 20, 3), (1, 10 ** 20),
])
def test_round_up_is_the_smallest_representable_at_or_above(fmt, num, den):
    x = Fraction(num, den)
    got = _round_up(x, fmt)
    assert Fraction(got) >= x, "round_up returned a value BELOW the exact one"
    stepped = _next_down(got, fmt)
    assert Fraction(stepped) < x, (
        "round_up was not tight: %r is also >= the exact value" % stepped)


def test_the_double_rounding_hazard_is_corrected():
    """Fraction -> binary64 -> binary32 can land on the wrong side.

    Rounding to nearest twice is not the same as rounding to nearest
    once, and the classic victim is a value just past the binary32
    halfway point. The correction loop exists for this and nothing else,
    so it gets a test that names it.
    """
    step = Fraction(_next_up(1.0, F32)) - Fraction(1.0)
    just_over_half = Fraction(1.0) + step / 2 + Fraction(1, 10 ** 30)
    down = _round_down(just_over_half, F32)
    up = _round_up(just_over_half, F32)
    assert Fraction(down) <= just_over_half <= Fraction(up)
    assert down == 1.0
    assert up == _next_up(1.0, F32)


# --- arithmetic contains the exact answer, in every operand class ------

@pytest.mark.parametrize("left_name,left", sorted(OPERAND_CLASSES.items()))
@pytest.mark.parametrize("right_name,right", sorted(OPERAND_CLASSES.items()))
@pytest.mark.parametrize("op", ["add", "sub", "mul"])
def test_every_operand_class_contains_the_exact_result(
        left_name, left, right_name, right, op):
    a = Interval.enclosing(Fraction(left), F32)
    b = Interval.enclosing(Fraction(right), F32)
    got = getattr(a, op)(b)
    exact = {"add": lambda x, y: x + y,
             "sub": lambda x, y: x - y,
             "mul": lambda x, y: x * y}[op](Fraction(left), Fraction(right))
    assert Fraction(got.lo) <= exact <= Fraction(got.hi), (
        "%s(%s, %s) produced [%r, %r], which does not contain the exact %s"
        % (op, left_name, right_name, got.lo, got.hi, exact))


def test_cancellation_does_not_produce_a_false_zero():
    """(1 + 1ulp) - 1 in binary32 is where a chosen epsilon goes wrong.

    The exact difference is eight orders of magnitude smaller than the
    operands, so a bound computed as relative error on the OPERANDS would
    swamp it completely and report "indistinguishable from zero". Exact
    arithmetic gives the answer exactly, because subtracting two nearby
    binary32 values is exact (Sterbenz), and the interval must be that
    single point rather than a band around it.
    """
    one_ulp_up = _next_up(1.0, F32)
    got = Interval.exact(one_ulp_up, F32).sub(Interval.exact(1.0, F32))
    assert got.lo == got.hi, ("the subtraction is exact, so the interval is "
                              "a point; any width here is invented")
    assert got.lo > 0.0, ("the difference is strictly positive and the "
                          "interval must say so, not straddle zero")
    assert Fraction(got.lo) == Fraction(one_ulp_up) - Fraction(1.0)
    assert not got.underflowed


def test_a_relative_bound_on_the_operands_would_have_swallowed_it():
    """THE FIXTURE THAT WOULD HAVE FOOLED IT, stated as a number.

    A 1e-6 relative tolerance on operands of magnitude 1 is 1e-6. The
    real difference is ~1.19e-7 -- eight times smaller. Any such rule
    calls a genuine one-ulp corruption "within tolerance".
    """
    one_ulp_up = _next_up(1.0, F32)
    difference = Fraction(one_ulp_up) - Fraction(1.0)
    assert difference < Fraction(1, 10 ** 6)
    got = Interval.exact(one_ulp_up, F32).sub(Interval.exact(1.0, F32))
    assert not got.contains(0.0)


def test_a_subnormal_result_is_flagged_rather_than_silently_denormal():
    a = Interval.exact(SUBNORMAL32, F32)
    b = Interval.exact(1.0, F32)
    got = a.mul(b)
    assert got.subnormal, ("a result inside the subnormal range has lost "
                           "significant bits and the certificate must say so")


def test_underflow_is_recorded_when_the_format_cannot_tell_it_from_zero():
    """A bound that ADMITS zero cannot support a nonzero claim.

    Directed rounding never collapses a positive exact value to [0, 0] --
    it rounds UP to the smallest subnormal -- so "rounded to zero" is the
    wrong test and an earlier version of this module got it wrong. The
    reachable fact is [0, smallest_subnormal]: true, but no longer able
    to distinguish the quantity from nothing.
    """
    tiny = Interval.enclosing(Fraction(SUBNORMAL32) / 4, F32)
    assert tiny.lo == 0.0 and tiny.hi == SUBNORMAL32
    assert tiny.contains(0.0)
    assert tiny.underflowed, (
        "the exact value was strictly positive and the interval admits "
        "zero; carrying that silently is how an unmeasured loss becomes a "
        "number somebody trusts")


def test_underflow_does_not_fire_on_a_bound_that_excludes_zero():
    """BOUNDARY. Without it, `underflowed` could be hard-wired True."""
    normal = Interval.enclosing(Fraction(1, 10), F32)
    assert normal.lo > 0.0
    assert not normal.underflowed


def test_underflow_does_not_fire_on_a_genuine_sign_change():
    """An interval that straddles zero because its OPERANDS did is not an
    underflow, and calling it one would put a scary word on ordinary
    arithmetic until nobody read it any more."""
    straddling = Interval(-1.0, 1.0, F32).mul(Interval.exact(1.0, F32))
    assert straddling.contains(0.0)
    assert not straddling.underflowed


# --- the format is part of the answer ---------------------------------

def test_a_cast_to_a_narrower_format_widens_outward_never_inward():
    exact_tenth = Fraction(1, 10)
    wide = Interval.enclosing(exact_tenth, F64)
    narrow = wide.to_format(F32)
    assert Fraction(narrow.lo) <= Fraction(wide.lo)
    assert Fraction(narrow.hi) >= Fraction(wide.hi)
    assert narrow.fmt == F32
    assert Fraction(narrow.lo) <= exact_tenth <= Fraction(narrow.hi)


def test_an_unknown_format_is_refused_rather_than_approximated():
    with pytest.raises(FidelityRefused, match="unknown binary format"):
        Interval.exact(1.0, "binary16")


def test_a_point_interval_on_a_value_the_format_cannot_hold_is_refused():
    """0.1 is not a binary32 value. Claiming it as a point is a lie."""
    with pytest.raises(FidelityRefused, match="not exactly representable"):
        Interval.exact(0.1, F32)


def test_a_representable_point_is_accepted():
    """BOUNDARY, or the check above could reject everything."""
    assert Interval.exact(0.25, F32).width == 0.0


# --- refusals ----------------------------------------------------------

def test_division_by_an_interval_containing_zero_refuses():
    with pytest.raises(FidelityRefused, match="contains zero"):
        Interval.exact(1.0).div(Interval(-1.0, 1.0))


def test_division_by_an_interval_touching_zero_at_an_endpoint_refuses():
    with pytest.raises(FidelityRefused, match="contains zero"):
        Interval.exact(1.0).div(Interval(0.0, 2.0))


def test_a_non_finite_endpoint_is_refused():
    with pytest.raises(FidelityRefused, match="not finite"):
        Interval(0.0, math.inf)


def test_an_inverted_interval_is_refused():
    with pytest.raises(FidelityRefused, match="inverted"):
        Interval(1.0, 0.0)


def test_a_nan_never_becomes_an_interval():
    with pytest.raises(FidelityRefused):
        Interval.exact(float("nan"))


def test_contains_is_false_for_nan_rather_than_raising():
    """A NaN destination coordinate is not inside any interval, and the
    caller must get a plain False so it can refuse for its own reason."""
    assert Interval(0.0, 1.0).contains(float("nan")) is False


# --- adjacent-code corruption ------------------------------------------

@pytest.mark.parametrize("fmt", [F32, F64])
def test_a_one_ulp_corruption_of_the_destination_is_caught(fmt):
    """THE FIXTURE THAT WOULD HAVE FOOLED IT. The bound has to be tight
    enough that the neighbouring representable value falls OUTSIDE it,
    or a corrupted coordinate reads as a rounding difference."""
    exact = Fraction(1, 3)
    band = Interval.enclosing(exact, fmt)
    assert band.contains(band.lo) and band.contains(band.hi)
    assert not band.contains(_next_down(band.lo, fmt))
    assert not band.contains(_next_up(band.hi, fmt))


def test_the_width_is_labelled_as_not_a_tolerance():
    body = Interval.enclosing(Fraction(1, 3), F32).to_dict()
    assert "not a tolerance" in body["what_the_width_is_not"]
    assert body["format"] == F32
    assert set(body) >= {"lo", "hi", "format", "width", "underflowed",
                         "subnormal"}


def test_negation_reverses_the_endpoints_without_widening():
    band = Interval.enclosing(Fraction(1, 3), F32)
    flipped = band.neg()
    assert flipped.lo == -band.hi and flipped.hi == -band.lo
    assert flipped.width == band.width
