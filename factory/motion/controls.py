"""Controls: what a rule, or a MEASURE, must demonstrate about itself.

This module is `certificate.check_negative_controls` extracted whole
and widened to KINDS. The negative case is carried over byte-for-byte
-- same reporting shape, same two-fault split, same tolerance -- so
that `certificate.py` can import it and the verdicts it produces for
the existing 42 gates do not change. The differential proof of that is
in `tests/unit/motion/test_controls.py`, which runs both
implementations over the whole library and compares the documents.

WHY IT HAD TO WIDEN. `c9_verify` already asked one good question of a
gate: does it still FAIL the build it is known to fail? That question
protects a RULE. It says nothing at all about the MEASURE the rule
reads, and `arm_range_sweep` is what happens then -- seven muscle
groups reported `measured: true`, five of them returned the same
constant 35.538 (`neutral_offset_from_rest_deg`), the sweep was
deterministic, it mirrored to a gap of exactly 0, it ran cleanly, and
it was worthless. Nothing in this repository could refuse it.

THE SIX KINDS, and what each one catches:

  positive          on an input whose true value is known
                    analytically, the instrument reports it within
                    tolerance. Nothing here ever proved a measure
                    reads RIGHT -- only that it reads.
  negative          on a known-bad input it reports the bad value.
                    `Gate.fails_on`, generalised.
  sensitivity       perturb the input and the output must move. A
                    measure that ignores its input is exactly Wave 0.
  discrimination    N distinct inputs must produce N distinct
                    outputs. Five groups reporting one constant fails
                    this BY CONSTRUCTION, and it is the cheapest of
                    the six.
  invariance        under a declared transform the output obeys a
                    declared LAW -- never an equality assumed for it.
  independent_path  a second implementation by different mathematics
                    agrees within tolerance.

THE REPORTING SHAPE IS THE ORIGINAL ONE, and the six field names mean
the same thing for every kind:

  still_fails                the observations that DEMONSTRATED this
                             control -- it did what it declares. The
                             name is the negative case's, kept because
                             `certificate.py` reads it and because a
                             second vocabulary for the same fact is a
                             second thing to learn.
  stopped_firing             THE INSTRUMENT (or the rule) is at fault:
                             it did not do what it declares, on
                             evidence that agrees about the numbers.
                             Somebody loosened a threshold, or the
                             measure stopped tracking its input.
  control_value_disagrees    THE DECLARATION AND THE EVIDENCE disagree
                             about what was measured. A provenance
                             fault, not a broken rule.
  demonstrated               this control was exercised and held.
  undemonstrated             nobody exercised it in this run. Not a
                             pass and not a failure -- some rules are
                             regressions that have never been
                             violated, and `no_webbing` is one.
  sound                      no control is in either fault bucket.

TWO DIFFERENT FAULTS, AND THEY NAME DIFFERENT FILES. That split is the
whole reason the original reported them apart, and it survives the
widening intact: `stopped_firing` sends a reader to the measure or the
threshold, `control_value_disagrees` sends them to whatever produced
the evidence. Reporting them as one costs a trip.

PURE HOST-SIDE PYTHON. Takes dicts of observations, not a Blender
object and not a live rig, so every branch is exercisable in the unit
suite without launching anything.
"""
from __future__ import annotations

from factory.motion.gates import FAIL, PASS

#: The six kinds, in the schema's own order.
KINDS = ("positive", "negative", "sensitivity", "discrimination",
         "invariance", "independent_path")

#: The laws an `invariance` control may declare. `moves_at_least` and
#: `all_distinct` are deliberately absent: they are what `sensitivity`
#: and `discrimination` assert, and an invariance control declaring
#: one would be asserting a different kind under the wrong name.
INVARIANCE_LAWS = ("equal", "negate", "mirror_axis_negate_angle",
                   "scale_linear", "invariant_under_rigid_motion",
                   "within_tolerance")

#: Carried over from `factory/rc1g/orbitalsensitivity.py`, where it was
#: fixed BEFORE any sensitivity in that module was read, and set below
#: Wave E's own rejected 0.2662 so it cannot have been drawn around an
#: inconvenient measurement. It is NOT used as a verdict here: a
#: sensitivity control is judged against the `min_response` its own
#: contract declares, in the output's own units, and this figure is a
#: dimensionless RELATIVE gain. It is reported beside the verdict as
#: `wireable`, so a measure that responds but too weakly to plan a
#: correction on is visible without being silently failed.
MIN_WIREABLE_SENSITIVITY = 0.10

#: The default margin below which two `discrimination` outputs are the
#: same number: none. A contract must declare `min_margin` and the
#: validator refuses one that does not, because "how far apart is
#: different" is exactly the number a lane may not invent.
#:
#: The same holds for `sensitivity.min_response`, `positive`'s
#: `tolerance` and `independent_path`'s `tolerance`.
REQUIRED_EXPECT = {
    "positive": ("value", "tolerance"),
    "sensitivity": ("min_response",),
    "discrimination": ("min_margin",),
    "independent_path": ("tolerance",),
    "invariance": ("law",),
    "negative": (),
}


# =====================================================================
# 1. The negative case, carried over unchanged
# =====================================================================


def check_negative_controls(gate_set, controls: dict) -> dict:
    """Does every gate still FAIL the build it is known to fail?

    `controls` maps a control name to a facts dict measured on that
    build. A gate that names a `fails_on` build and does not fail it
    here has stopped working, and saying so is the only reason the
    other verdicts can be believed.

    A gate whose `fails_on` is empty is reported as UNDEMONSTRATED --
    not as a failure, because some rules are genuine regressions that
    have never been violated, and not as a pass either.

    LIFTED VERBATIM out of `factory/motion/certificate.py`. The body is
    unchanged on purpose: `test_controls.py` runs this and the
    original over every gate in the library and compares the whole
    document, so "the extraction changed no verdict" is checked rather
    than asserted.
    """
    rows = {}
    for gate in gate_set.gates:
        if gate.name in gate_set.not_applicable:
            continue
        if not gate.fails_on:
            rows[gate.name] = {
                "gate": gate.name,
                "demonstrated": False,
                "why": "this gate names no build it is known to "
                       "fail, so nothing here proves it can fire",
            }
            continue
        still_fails = []
        stopped = []
        disagrees = []
        for control, facts in sorted(controls.items()):
            if control not in gate.fails_on:
                continue
            verdict = gate.evaluate(facts)
            if verdict["status"] == FAIL:
                still_fails.append(
                    {"control": control,
                     "measured": verdict.get("measured"),
                     "claimed": gate.fails_on[control]})
                continue
            if verdict["status"] != PASS:
                # UNMEASURED against a control is not a demonstration
                # and not a broken gate either: the control facts
                # simply do not carry the field. Said, not counted.
                continue
            row = {"control": control,
                   "measured": verdict.get("measured"),
                   "claimed": gate.fails_on[control],
                   "limit": verdict.get("limit")}
            # TWO DIFFERENT FAULTS, and they name different repairs.
            #
            #   * the control build measures the value the gate claims
            #     it does, and the gate passes anyway -- the RULE
            #     changed, and somebody loosened a threshold;
            #   * the control build measures something ELSE -- the
            #     recorded control value and the fact block disagree
            #     about what was measured, which is a provenance fault
            #     in the evidence, not in the rule.
            #
            # Both refuse. Reporting them as one would send whoever
            # reads the refusal to the wrong file.
            if same_number(verdict.get("measured"),
                           gate.fails_on[control]):
                stopped.append(row)
            else:
                disagrees.append(row)
        named = sorted(gate.fails_on)
        available = sorted(set(named) & set(controls))
        rows[gate.name] = {
            "gate": gate.name,
            "names": named,
            "controls_available": available,
            "still_fails": still_fails,
            "stopped_firing": stopped,
            "control_value_disagrees": disagrees,
            "passed_a_control_it_should_fail": sorted(
                row["control"] for row in stopped + disagrees),
            "demonstrated": bool(still_fails),
            "why": (None if still_fails else
                    "no control build this gate names was supplied, "
                    "so it was not demonstrated in this run"),
        }
    broken = sorted(name for name, row in rows.items()
                    if row.get("stopped_firing"))
    disagreeing = sorted(name for name, row in rows.items()
                         if row.get("control_value_disagrees"))
    demonstrated_names = sorted(
        name for name, row in rows.items() if row["demonstrated"])
    undemonstrated = sorted(
        name for name, row in rows.items() if not row["demonstrated"])
    return {"rows": rows,
            "gates_that_stopped_firing": broken,
            "gates_whose_control_value_disagrees": disagreeing,
            "undemonstrated": undemonstrated,
            # A gate that STOPPED firing, or whose recorded control
            # value is not what that build measures, cannot be
            # vouched for. A gate that was simply not exercised in
            # this run is a different thing, and requiring every
            # control build to be present for every certificate would
            # make certifying a NEW avatar impossible.
            # A gate that STOPPED firing, or whose recorded control
            # value is not what that build measures, cannot be
            # vouched for. A gate that was simply not exercised in
            # this run is a different thing, and requiring every
            # control build to be present for every certificate would
            # make certifying a NEW avatar impossible.
            #
            # BUT ZERO DEMONSTRATIONS IS VOID, NOT SOUND. This used to
            # read `not (broken or disagreeing)` alone, and UNMEASURED
            # verdicts are `continue`d past, so a wrongly shaped
            # control run left BOTH fault buckets empty and reported
            # sound while demonstrating nothing. Measured: 38 of 38
            # gates undemonstrated, sound True. A soundness claim that
            # survives having checked nothing is exactly the vacuous
            # PASS this module exists to prevent -- the same shape as
            # the flat-dict run that printed PASS for four builds
            # including the known-bad.
            "demonstrated": demonstrated_names,
            # VACUOUS means an attempt was made and proved
            # nothing -- controls WERE supplied and not one
            # gate was demonstrated. Supplying none is a
            # different thing and stays sound: some rules are
            # genuine regressions that have never been
            # violated, and requiring a control build for
            # every gate would make certifying a NEW avatar
            # impossible. The danger is believing you ran
            # controls when you did not.
            "vacuous": bool(controls) and not demonstrated_names,
            "sound": not (broken or disagreeing)
                     and not (bool(controls)
                              and not demonstrated_names)}


def same_number(measured, claimed, tolerance=1e-3) -> bool:
    """Is the measured value the one the control says that build has?

    Loose on purpose: `fails_on` records numbers as they were written
    down at the time, to three or four places, and 0.406 against a
    measured 0.40612 is the same measurement.
    """
    try:
        return abs(float(measured) - float(claimed)) <= tolerance
    except (TypeError, ValueError):
        return measured == claimed


#: The private name `certificate.py` used. Kept so the extraction is a
#: move rather than a rename.
_same_number = same_number


# =====================================================================
# 2. The arithmetic, lifted rather than reinvented
# =====================================================================


def relative(value, base):
    """`orbitalsensitivity._relative`: fractional change from a base.

    None when the base is zero, because a fractional change from zero
    is not a number and reporting one would be inventing a reading.
    """
    if base is None or value is None:
        return None
    base = float(base)
    if base == 0.0:
        return None
    return (float(value) - base) / abs(base)


def gain(value, base, fraction):
    """`orbitalsensitivity._sensitivity`: relative change per unit of
    input fraction. None at fraction 0, which is the null control."""
    if fraction in (None, 0.0):
        return None
    change = relative(value, base)
    return None if change is None else change / float(fraction)


def _as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _rows(observation, key):
    """A control's observation may carry one row or many. Normalised
    to a list either way, so the report shape does not depend on how
    many inputs somebody happened to supply."""
    if observation is None:
        return []
    if isinstance(observation, dict) and key in observation:
        value = observation[key]
        if isinstance(value, list):
            return list(value)
        return [value]
    if isinstance(observation, list):
        return list(observation)
    return [observation]


# =====================================================================
# 3. The six kinds
# =====================================================================


def _blank(control) -> dict:
    return {"control_id": control.get("control_id"),
            "kind": control.get("kind"),
            "why": control.get("why"),
            "still_fails": [],
            "stopped_firing": [],
            "control_value_disagrees": [],
            "measurements": [],
            "demonstrated": False,
            "not_observed": None}


def _undemonstrated(row, why: str) -> dict:
    row["not_observed"] = why
    row["demonstrated"] = False
    return row


def run_positive(control, observation) -> dict:
    """On an input whose true value is known, does it read right?

    A reading outside tolerance goes to `control_value_disagrees`, not
    to `stopped_firing`: the analytic value and the instrument are two
    numbers about the same input and a human decides which is wrong.
    Neither may be edited to make the other fit.
    """
    row = _blank(control)
    expect = control.get("expect") or {}
    truth = _as_float(expect.get("value"))
    tolerance = _as_float(expect.get("tolerance"))
    readings = _rows(observation, "measured")
    if not readings:
        return _undemonstrated(
            row, "no reading was supplied for this control, so "
                 "nothing here shows the measure reads the value it "
                 "is meant to read")
    if truth is None or tolerance is None:
        return _undemonstrated(
            row, "the control declares no analytic value and "
                 "tolerance to compare a reading against")
    for reading in readings:
        entry = reading if isinstance(reading, dict) else {
            "measured": reading}
        measured = _as_float(entry.get("measured"))
        deviation = (None if measured is None
                     else abs(measured - truth))
        record = {"label": entry.get("label"),
                  "measured": entry.get("measured"),
                  "known_value": expect.get("value"),
                  "deviation": deviation,
                  "tolerance": tolerance}
        row["measurements"].append(record)
        if deviation is not None and deviation <= tolerance:
            row["still_fails"].append(record)
        else:
            row["control_value_disagrees"].append(record)
    row["demonstrated"] = bool(row["still_fails"]) and not (
        row["control_value_disagrees"])
    return row


def run_negative(control, observation) -> dict:
    """On a known-bad input, does it report the bad value?

    `fails_on` maps a build tag to the value that build is known to
    measure -- `Gate.fails_on`, unchanged. The observation supplies
    what the instrument actually read on that build, and optionally
    whether the downstream rule FIRED on it.

    The same two-fault split as the gate version: the instrument reads
    the claimed bad value and the rule passes it anyway (the rule
    changed -> `stopped_firing`), against the instrument reading
    something else entirely (the record and the evidence disagree ->
    `control_value_disagrees`).
    """
    row = _blank(control)
    claims = dict(control.get("fails_on") or {})
    if not claims:
        # `no_webbing`'s argument, generalised: no build in this
        # lineage is webbed, so recording one would claim a build
        # fails that does not.
        return _undemonstrated(
            row, "this control names no known-bad input, so nothing "
                 "here proves the measure can report one")
    observed = observation if isinstance(observation, dict) else {}
    supplied = observed.get("measured")
    if not isinstance(supplied, dict):
        supplied = observed
    for tag in sorted(claims):
        if tag not in supplied:
            continue
        entry = supplied[tag]
        entry = entry if isinstance(entry, dict) else {
            "measured": entry}
        measured = entry.get("measured")
        fired = entry.get("fired")
        record = {"control": tag, "measured": measured,
                  "claimed": claims[tag], "fired": fired}
        row["measurements"].append(record)
        if not same_number(measured, claims[tag]):
            row["control_value_disagrees"].append(record)
        elif fired is False:
            row["stopped_firing"].append(record)
        else:
            row["still_fails"].append(record)
    if not row["measurements"]:
        return _undemonstrated(
            row, f"no known-bad input this control names was "
                 f"supplied ({sorted(claims)}), so it was not "
                 f"demonstrated in this run")
    row["demonstrated"] = bool(row["still_fails"]) and not (
        row["stopped_firing"] or row["control_value_disagrees"])
    return row


def run_sensitivity(control, observation) -> dict:
    """Perturb the input; the output must move.

    THIS IS THE WAVE 0 CONTROL. A measure whose reading does not
    change when its input does is reporting something other than what
    it was asked, and `stopped_firing` is the right bucket for it:
    the fault is in the instrument, and nobody's recorded numbers
    disagree.

    Judged against `min_response`, in the OUTPUT's own units, which
    the contract declares. The dimensionless relative gain is reported
    beside it -- `orbitalsensitivity`'s figure, computed by its own
    arithmetic -- together with `wireable`, which is that gain against
    `MIN_WIREABLE_SENSITIVITY`. `wireable` is an observation and never
    a verdict: a measure that responds too weakly to plan a correction
    on is a different finding from one that does not respond.
    """
    row = _blank(control)
    expect = control.get("expect") or {}
    floor = _as_float(expect.get("min_response"))
    observed = observation if isinstance(observation, dict) else {}
    base = _as_float(observed.get("baseline"))
    points = _rows(observed, "points")
    if base is None or not points:
        return _undemonstrated(
            row, "no baseline and perturbed readings were supplied, "
                 "so nothing here shows the measure responds to its "
                 "input at all")
    if floor is None:
        return _undemonstrated(
            row, "the control declares no min_response, so there is "
                 "no stated size of movement to judge against")
    changes = []
    gains = []
    for point in points:
        entry = point if isinstance(point, dict) else {"value": point}
        value = _as_float(entry.get("value"))
        fraction = _as_float(entry.get("fraction"))
        change = None if value is None else abs(value - base)
        this_gain = gain(value, base, fraction)
        record = {"fraction": fraction, "value": entry.get("value"),
                  "change": change, "relative": relative(value, base),
                  "gain": this_gain}
        row["measurements"].append(record)
        if fraction == 0.0:
            # The null control: the harness itself must change
            # nothing. Recorded, never counted as a response.
            record["null_control"] = True
            record["null_control_exact"] = (value == base)
            continue
        if change is not None:
            changes.append(change)
        if this_gain is not None:
            gains.append(this_gain)
    biggest = max(changes) if changes else None
    strongest = max((abs(g) for g in gains), default=None)
    verdict = {"min_response": floor,
               "max_abs_change": biggest,
               "max_abs_gain": strongest,
               "wireable": (None if strongest is None
                            else strongest >= MIN_WIREABLE_SENSITIVITY),
               "min_wireable_sensitivity": MIN_WIREABLE_SENSITIVITY,
               "null_controls_exact": all(
                   record.get("null_control_exact", True)
                   for record in row["measurements"])}
    row["response"] = verdict
    if biggest is None:
        return _undemonstrated(
            row, "every perturbed reading was unreadable, so the "
                 "response could not be measured")
    if biggest >= floor:
        row["still_fails"].append(verdict)
        row["demonstrated"] = True
    else:
        verdict["why"] = (
            f"the largest change this measure produced under any "
            f"declared perturbation was {biggest}, below the "
            f"{floor} it declares. A measure that does not move when "
            f"its input does is reporting something other than what "
            f"it was asked.")
        row["stopped_firing"].append(verdict)
    if not verdict["null_controls_exact"]:
        # A null variant that differs from the baseline makes every
        # sensitivity above it noise, so it refuses on its own.
        row["stopped_firing"].append(
            {"why": "a zero-perturbation reading differs from the "
                    "baseline, so the harness itself changes the "
                    "measurement and every response above is noise",
             "min_response": floor})
        row["demonstrated"] = False
    return row


def run_discrimination(control, observation) -> dict:
    """N distinct inputs must produce N distinct outputs.

    THE CHEAPEST OF THE SIX, and the one that catches five muscle
    groups reporting one constant by construction. Every pair closer
    than `min_margin` is reported, and the repeated values are named
    -- the constant itself is the finding, not the fact that a check
    failed.
    """
    row = _blank(control)
    expect = control.get("expect") or {}
    margin = _as_float(expect.get("min_margin"))
    observed = observation if isinstance(observation, dict) else {}
    outputs = observed.get("outputs")
    if not isinstance(outputs, dict) or len(outputs) < 2:
        return _undemonstrated(
            row, "fewer than two labelled outputs were supplied, so "
                 "nothing here shows the measure can tell two inputs "
                 "apart")
    if margin is None:
        return _undemonstrated(
            row, "the control declares no min_margin, so there is no "
                 "stated distance at which two outputs count as "
                 "different")
    labels = sorted(outputs)
    values = {label: _as_float(outputs[label]) for label in labels}
    unreadable = [label for label in labels if values[label] is None]
    collapsed = []
    gaps = []
    for i, left in enumerate(labels):
        for right in labels[i + 1:]:
            a, b = values[left], values[right]
            if a is None or b is None:
                continue
            distance = abs(a - b)
            gaps.append(distance)
            if distance < margin:
                collapsed.append({"a": left, "b": right,
                                  "value_a": outputs[left],
                                  "value_b": outputs[right],
                                  "distance": distance,
                                  "min_margin": margin})
    row["measurements"] = [{"label": label, "value": outputs[label]}
                           for label in labels]
    row["closest_pair_distance"] = min(gaps) if gaps else None
    row["unreadable_outputs"] = unreadable
    if collapsed:
        constants = sorted(
            {outputs[pair["a"]] for pair in collapsed}
            | {outputs[pair["b"]] for pair in collapsed},
            key=repr)
        involved = sorted(
            {pair["a"] for pair in collapsed}
            | {pair["b"] for pair in collapsed})
        row["stopped_firing"].append({
            "collapsed_pairs": collapsed,
            "outputs_involved": involved,
            "repeated_values": constants,
            "min_margin": margin,
            "why": f"{len(involved)} of {len(labels)} distinct inputs "
                   f"produced outputs closer together than the "
                   f"{margin} this control declares: "
                   f"{constants}. A measure that returns one number "
                   f"for several different inputs is not measuring "
                   f"them."})
        return row
    if unreadable:
        return _undemonstrated(
            row, f"these outputs could not be read as numbers, so "
                 f"they could not be told apart: {unreadable}")
    row["still_fails"].append({"outputs": len(labels),
                               "closest_pair_distance": min(gaps),
                               "min_margin": margin})
    row["demonstrated"] = True
    return row


def _law_holds(law, before, after, expect):
    """(holds, expected_after, why) for one transformed pair."""
    tolerance = _as_float(expect.get("tolerance")) or 0.0
    if before is None or after is None:
        return None, None, "one side of the pair is unreadable"
    if law in ("equal", "invariant_under_rigid_motion",
               "within_tolerance"):
        wanted = before
    elif law in ("negate", "mirror_axis_negate_angle"):
        wanted = -before
    elif law == "scale_linear":
        factor = _as_float(expect.get("value"))
        if factor is None:
            return None, None, ("scale_linear declares no factor to "
                                "scale by")
        wanted = before * factor
    else:
        return None, None, f"{law!r} is not an invariance law"
    return abs(after - wanted) <= tolerance, wanted, None


def run_invariance(control, observation) -> dict:
    """Under a declared transform, the output obeys a declared LAW.

    A LAW, NOT AN EQUALITY. A rotation is a pseudo-vector: reflecting
    R across a plane with matrix M gives M R M, a rotation about the
    axis M.a by the angle MINUS theta. So the mirror of "+45 degrees
    about local Z" is "-45 degrees about local Z", and a check that
    demands the two sides AGREE passes exactly when the rig is being
    driven wrong. Wave 0's `worst_mirror_gap_deg` was exactly 0 on
    garbage, and `contracts/anatomy/lord-zyvrax.json` records left -Z
    against right +Z for the same reason.

    The validator refuses `law: equal` on a rotational quantity
    outright, so this function never sees that combination from a
    loaded contract. A violation found here is the instrument
    breaking its own declared law: `stopped_firing`.
    """
    row = _blank(control)
    expect = control.get("expect") or {}
    law = expect.get("law")
    rotational = bool(expect.get("quantity_is_rotational"))
    pairs = _rows(observation, "pairs")
    if not pairs:
        return _undemonstrated(
            row, "no transformed pairs were supplied, so the law was "
                 "not exercised")
    if law is None:
        return _undemonstrated(
            row, "the control declares no law, so there is nothing "
                 "for the transformed output to obey")
    for pair in pairs:
        entry = pair if isinstance(pair, dict) else {}
        before = _as_float(entry.get("value"))
        after = _as_float(entry.get("transformed"))
        holds, wanted, why = _law_holds(law, before, after, expect)
        record = {"label": entry.get("label"),
                  "value": entry.get("value"),
                  "transformed": entry.get("transformed"),
                  "law": law,
                  "expected_transformed": wanted,
                  "tolerance": _as_float(expect.get("tolerance")) or 0.0,
                  "quantity_is_rotational": rotational}
        if why:
            record["why"] = why
        row["measurements"].append(record)
        if holds:
            row["still_fails"].append(record)
        elif holds is None:
            row["control_value_disagrees"].append(record)
        else:
            if (rotational and law == "mirror_axis_negate_angle"
                    and before not in (None, 0.0)
                    and abs(after - before) <= (
                        _as_float(expect.get("tolerance")) or 0.0)):
                # THE WAVE 0 SIGNATURE, named rather than left as a
                # number: the two sides agree exactly, which for a
                # rotation is what a rig driven wrong on both sides
                # looks like.
                record["why"] = (
                    "the transformed rotation EQUALS the original "
                    "instead of negating it. A mirror gap of exactly "
                    "0 on a rotational quantity is what a pose driven "
                    "identically on both sides reports, not what a "
                    "mirrored rig reports.")
            row["stopped_firing"].append(record)
    row["demonstrated"] = bool(row["still_fails"]) and not (
        row["stopped_firing"] or row["control_value_disagrees"])
    return row


def run_independent_path(control, observation) -> dict:
    """A second implementation, by different mathematics, agrees.

    A disagreement is `control_value_disagrees` and never
    `stopped_firing`: two implementations produced two numbers and
    nothing here says which one is right. A human resolves it, and
    neither number may be edited to make the other fit.
    """
    row = _blank(control)
    expect = control.get("expect") or {}
    tolerance = _as_float(expect.get("tolerance"))
    pairs = _rows(observation, "pairs")
    if not pairs:
        return _undemonstrated(
            row, "no pair of readings from the two implementations "
                 "was supplied, so nothing was cross-checked")
    if tolerance is None:
        return _undemonstrated(
            row, "the control declares no tolerance, so there is no "
                 "stated distance at which the two paths agree")
    for pair in pairs:
        entry = pair if isinstance(pair, dict) else {}
        primary = _as_float(entry.get("primary"))
        other = _as_float(entry.get("independent"))
        deviation = (None if primary is None or other is None
                     else abs(primary - other))
        record = {"label": entry.get("label"),
                  "primary": entry.get("primary"),
                  "independent": entry.get("independent"),
                  "deviation": deviation,
                  "tolerance": tolerance}
        row["measurements"].append(record)
        if deviation is not None and deviation <= tolerance:
            row["still_fails"].append(record)
        else:
            row["control_value_disagrees"].append(record)
    row["demonstrated"] = bool(row["still_fails"]) and not (
        row["control_value_disagrees"])
    return row


RUNNERS = {
    "positive": run_positive,
    "negative": run_negative,
    "sensitivity": run_sensitivity,
    "discrimination": run_discrimination,
    "invariance": run_invariance,
    "independent_path": run_independent_path,
}


# =====================================================================
# 4. The whole set
# =====================================================================


def run_control(control: dict, observation=None) -> dict:
    """One control against its observation, whatever kind it is."""
    kind = control.get("kind")
    runner = RUNNERS.get(kind)
    if runner is None:
        row = _blank(control)
        return _undemonstrated(
            row, f"unknown control kind {kind!r}; known: "
                 f"{list(KINDS)}")
    return runner(control, observation)


def check_controls(controls, observations=None) -> dict:
    """Every control in a set, reported in the original shape.

    ALL FAULTS AT ONCE. Never stops at the first, because a report
    that names one violation costs an operator a round trip per
    remaining violation -- the same discipline `factory validate`
    applies to a spec.
    """
    observations = dict(observations or {})
    rows = {}
    for control in controls or []:
        control_id = control.get("control_id")
        rows[control_id] = run_control(
            control, observations.get(control_id))
    stopped = sorted(name for name, row in rows.items()
                     if row.get("stopped_firing"))
    disagreeing = sorted(name for name, row in rows.items()
                         if row.get("control_value_disagrees"))
    demonstrated = sorted(name for name, row in rows.items()
                          if row.get("demonstrated"))
    undemonstrated = sorted(name for name, row in rows.items()
                            if not row.get("demonstrated"))
    declared = {name for name in rows}
    unmatched = sorted(set(observations) - declared)
    return {
        "rows": rows,
        "controls_that_stopped_firing": stopped,
        "controls_whose_value_disagrees": disagreeing,
        "demonstrated": demonstrated,
        "undemonstrated": undemonstrated,
        # Evidence nobody declared a control for. It is not a
        # measurement this contract is answerable for, and quietly
        # counting it would let a report be improved by adding files.
        "observations_for_undeclared_controls": unmatched,
        "kinds_demonstrated": sorted(
            {rows[name].get("kind") for name in demonstrated}
            - {None}),
        # A control that FAILED cannot be vouched for. A control that
        # was simply not exercised in this run is a different thing,
        # and requiring every control to be observed for every report
        # would make reporting on a NEW instrument impossible.
        "sound": not (stopped or disagreeing or unmatched),
    }
