"""Reachable-span screening, and the hypothesis it proved backwards.

WHAT THIS FILE IS FOR. Two instruments decide whether a thumb can pinch, and
they answer different questions:

  * `reach_span_mm` SCREENS OUT an impossible chain. It is invariant under the
    axis choice -- a property of bone lengths and flexion bands alone -- so it
    can say "no chain of this length reaches that target" with certainty and
    without Blender.
  * Only a CONTROLLED BLENDER MEASUREMENT may certify a hinge solution. The
    pure model's solved gaps are optimiser outputs; on the current rig the
    model starts 5.60 mm away from Blender's measured gap.

A screen is not a certificate. This file keeps both halves executable, and
keeps the Lead's own inverted hypothesis executable with them, because the
inversion is the reusable lesson.

THE SUPERSEDED HYPOTHESIS, stated so it cannot quietly return. The Lead
measured that the thumb's min-fold floor more than doubled -- 29.3638 mm on the
49.34 mm chain, 69.1365 mm on the 112 mm chain -- and inferred the longer chain
had put the target out of reach. Measured on the real candidate, the posed
target sits at 83.9091 mm: INSIDE the span, with 14.77 mm to spare. `min_fold`
bound the SHORT thumb and does not bind the long one. The longer chain is
better for this problem, and the defect is the hinge.

CORRECTION, 2026-09-04, lane `zhr-adversarial`. **The 14.77 mm is the
instrument's own margin, not the rig's.** `reach_span_mm` computes the span
about an axis it invents perpendicular to the chain, not about the axis the rig
actually curls around. Measured about the ELECTED axis, the margin is
**0.4816 mm**, and the verdict flips at an IP band of **77.996 deg** against a
shipped, hard-coded, UNMEASURED 80.0 in `ts.DEFAULT_THUMB_LIMITS`. The
insensitivity that made the prior look harmless -- the span reports the target
inside at every band from 60 to 110 deg -- is an artefact of the same bug.

RESOLVED 2026-09-04 by lane `z16-solver-axis-truth`: `reach_span_mm` now
REQUIRES the axis, and the tests below pass the elected one. The verdict it
yields is that the 112 mm chain IS exonerated at the shipped bands -- by
**0.481649 mm**, against a floor that moves 2.0 mm per degree of a band nobody
measured. The chain is not too long; it is not too long by less than half a
millimetre, and the campaign had been quoting a margin thirty times larger.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from factory.motion import thumbsolve as ts

REPO_ROOT = Path(__file__).resolve().parents[3]
FX_CURRENT = (REPO_ROOT / "tests" / "fixtures" / "motion"
              / "zyvrax-thumb-pinch-geometry-8.4.0.json")
FX_SHORT = (REPO_ROOT / "tests" / "fixtures" / "motion"
            / "zyvrax-thumb-pinch-geometry.json")

#: `factory/motion/hand.py:16,66`. O3's limit is NEGATIVE on purpose: a thumb
#: base DISTAL of the knuckle row (a positive fraction) is the paw signature.
OPPOSITION_GATES = {
    "thumb_opposition_deg": ("ge", 30.0),
    "thumb_base_proximal_fraction": ("le", -0.25),
    "thumb_flexion_plane_deg": ("ge", 45.0),
}


def _doc(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _thumb_chain(doc: dict, side: str = "Left"):
    rows = doc["sides"][side]["rest_chain_palm_mm"]["Thumb"]
    return ts.chain_from_palm_rows("Thumb", rows), sum(
        r["length_mm"] for r in rows)


def _posed_index_tip(doc: dict, side: str = "Left"):
    tip = doc["sides"][side]["blender_pinch_tip_palm_mm"]["Index"]
    return (tip["F"], tip["S"], tip["N"])


def _gate_row(facts: dict) -> dict:
    out = {}
    for fact, (kind, limit) in OPPOSITION_GATES.items():
        value = facts.get(fact)
        if value is None:
            out[fact] = None
            continue
        out[fact] = (value >= limit) if kind == "ge" else (value <= limit)
    return out


# --- the screen itself -----------------------------------------------

@pytest.mark.parametrize("side", ["Left", "Right"])
def test_the_posed_target_is_inside_the_current_chains_reachable_span(side):
    """THE MEASUREMENT THAT SETTLED IT.

    Taken on the exact candidate, `8.4.0-pc-thumb-flesh/f2-tight.blend`,
    through the pinned Blender probe. The span is axis-independent, so
    this holds whatever hinge is eventually elected.
    """
    doc = _doc(FX_CURRENT)
    chain, total = _thumb_chain(doc, side)
    # THE AXIS IS NOW REQUIRED, and passing the ELECTED one is the whole
    # correction: this call used to get an invented perpendicular, which
    # on this rig is 31.999974 deg away from what the thumb curls about.
    axis = ts.problem_from_geometry(doc, side).thumb_axis
    lo, hi = ts.reach_span_mm(chain, ts.DEFAULT_THUMB_LIMITS, axis)
    target = math.dist(chain.root, _posed_index_tip(doc, side))

    assert total == pytest.approx(112.0, abs=0.01), total
    # 83.4275 about the ELECTED axis, where the invented one said 69.136.
    assert lo == pytest.approx(83.4275, abs=0.01), lo
    assert target == pytest.approx(83.909, abs=0.01), target
    assert lo < target < hi, (
        f"the posed target at {target:.4f} mm must lie inside the "
        f"reachable span [{lo:.4f}, {hi:.4f}] -- outside it, NO hinge "
        f"can close the pinch and the chain itself is the defect")


def test_the_short_chain_is_the_one_min_fold_bound(side="Left"):
    """THE INVERSION, kept executable.

    The Lead inferred from the doubled min-fold floor that the LONG chain
    could not reach. It is the SHORT chain whose target falls inside its
    own fold radius -- which is what `min_fold` binding means.
    """
    doc = _doc(FX_SHORT)
    chain, total = _thumb_chain(doc, side)
    # On 0.9.0 the elected axis IS perpendicular to 0.0000 deg, so this
    # is a bit-exact no-op -- which is the control on the correction.
    axis = ts.problem_from_geometry(doc, side).thumb_axis
    lo, _ = ts.reach_span_mm(chain, ts.DEFAULT_THUMB_LIMITS, axis)
    target = math.dist(chain.root, _posed_index_tip(doc, side))

    assert total == pytest.approx(49.34, abs=0.01), total
    assert target < lo, (
        f"on the 49.34 mm chain the target ({target:.4f} mm) sits INSIDE "
        f"the fold radius ({lo:.4f} mm) -- the thumb overshoots it, and "
        f"that is the `min_fold` constraint the solver reports")


def test_min_fold_binds_the_short_rig_and_not_the_current_one():
    """The two rigs' binding constraints differ, and that is the finding."""
    short = ts.report_for_fixture(str(FX_SHORT), "Left", gate_constrained=True)
    current = ts.report_for_fixture(str(FX_CURRENT), "Left",
                                    gate_constrained=True)

    assert "min_fold" in short["regimes"]["curl_only"]["binding_constraint"]
    assert "min_fold" not in current["regimes"]["curl_only"]["binding_constraint"]
    assert "curl_plane" in current["regimes"]["curl_only"]["binding_constraint"], (
        "the current rig's single binding constraint must be the curl plane; "
        "if that changes, the hinge diagnosis changes with it")


# --- the opposition gates, which decide whether a solve is legitimate --

def test_the_current_rig_passes_all_three_opposition_gates_at_rest():
    """Uncelebrated, and it is why `gate_constrained` changes nothing here.

    `contracts/hands/lord-zyvrax.json` records that *"No generation has
    ever scored thumb_opposition PASS"*. The 8.4.0 lineage does, at rest,
    before any solve -- so the gate constraint on the solver is SATISFIED
    rather than inactive, which are very different things.
    """
    doc = _doc(FX_CURRENT)
    for side in ("Left", "Right"):
        row = _gate_row(doc["sides"][side]["opposition"])
        assert all(row.values()), (side, row,
                                   doc["sides"][side]["opposition"])


def test_the_short_rig_fails_all_three_and_that_is_the_control():
    """Without this, the test above proves only that the gates are lax."""
    doc = _doc(FX_SHORT)
    for side in ("Left", "Right"):
        row = _gate_row(doc["sides"][side]["opposition"])
        assert not any(row.values()), (side, row)


def test_o3_rewards_a_negative_fraction_and_a_paw_scores_positive():
    """O3's limit is `<= -0.25`, and the sign is the whole point.

    A positive `thumb_base_proximal_fraction` means the thumb base sits
    DISTAL of the knuckle row, which the anatomy contract calls the paw
    signature and measures at +0.1131 on the shipped master. Reading the
    gate as "magnitude over 0.25" would pass exactly the hand it exists
    to fail.
    """
    kind, limit = OPPOSITION_GATES["thumb_base_proximal_fraction"]
    assert (kind, limit) == ("le", -0.25)

    paw = {"thumb_base_proximal_fraction": +0.1131}
    opposable = {"thumb_base_proximal_fraction": -0.2820}
    assert _gate_row(paw)["thumb_base_proximal_fraction"] is False
    assert _gate_row(opposable)["thumb_base_proximal_fraction"] is True


# --- what a model zero does and does not mean ------------------------

def test_two_regimes_reach_zero_and_neither_is_a_certificate():
    """`curl_and_axis` and `reorient_root` both solve to 0.0000 mm with no
    floor binding. That is MATHEMATICAL FEASIBILITY, not a pinch result.

    The model starts 5.60 mm from Blender's measured gap on this rig
    (58.3502 modelled vs 52.7458 measured), where the same model was
    within 0.56 mm on the short one. A screen may refuse; only a
    controlled Blender measurement may certify.
    """
    rep = ts.report_for_fixture(str(FX_CURRENT), "Left", gate_constrained=True)
    solved = {r: rep["regimes"][r]["solved_gap_mm"]
              for r in ("curl_and_axis", "reorient_root")}
    assert all(v == pytest.approx(0.0, abs=1e-6) for v in solved.values()), solved
    for name in solved:
        assert not rep["regimes"][name]["binding_constraint"].startswith(
            ("curl_plane", "min_fold")), name

    doc = _doc(FX_CURRENT)
    measured = doc["sides"]["Left"]["blender_thumb_pinch_gap_mm"]
    modelled = rep["current_gap_mm"]
    assert abs(modelled - measured) > 1.0, (
        "the model and Blender disagree by more than a millimetre on this "
        "rig; if they ever agree closely, revisit whether a model zero may "
        "be trusted further than it is trusted here")


def test_the_fixture_reproduces_the_lanes_independently_measured_gap():
    """THE CONTROL ON THE PROBE ITSELF.

    `z12-thumb-flesh` measured `bone_tail_gap_mm` 52.7458 with its own
    instrument. The regenerated fixture computes 52.745786 from the probe's
    posed tips. Two instruments, four decimals -- which is why this
    fixture is trusted where the Lead's hand-built pipeline was discarded
    for failing its control by 17.4 mm.
    """
    doc = _doc(FX_CURRENT)
    for side in ("Left", "Right"):
        assert doc["sides"][side]["blender_thumb_pinch_gap_mm"] == pytest.approx(
            52.7458, abs=0.001), side


def test_the_current_fixture_names_the_candidate_it_was_measured_on():
    """A fixture that cannot say which build it came from is how the 0.9.0
    numbers were cited for four lanes as though they described the rig
    that ships."""
    prov = _doc(FX_CURRENT)["provenance"]
    assert "8.4.0-pc-thumb-flesh" in prov["source_blend"]
    assert "f2-tight" in prov["source_blend"]
    assert len(prov.get("source_blend_sha256") or "") == 64
    assert "0.9.0" in _doc(FX_SHORT)["provenance"]["source_blend"]


# --- which of the two surviving solutions mirrors ---------------------

def _axis_angle_deg(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / (na * nb)))))


def _solutions(regime: str) -> dict:
    return {side: ts.report_for_fixture(str(FX_CURRENT), side,
                                        gate_constrained=True)
            ["regimes"][regime]
            for side in ("Left", "Right")}


def test_curl_and_axis_mirrors_and_leaves_the_rest_frame_alone():
    """The cheaper of the two surviving solutions, and the better-behaved.

    A rotation axis is a PSEUDO-VECTOR, so the contract's own mirror rule
    is `reflect_S(axis_Right) == -axis_Left` -- S being the across-palm
    axis of the palm frame. `curl_and_axis` satisfies it to 0.73 deg and
    reports a root rotation of exactly zero on both sides: it re-rolls
    the thumb bones and moves nothing.
    """
    sol = _solutions("curl_and_axis")
    L, R = sol["Left"]["thumb_axis"], sol["Right"]["thumb_axis"]
    mirrored = (R[0], -R[1], R[2])
    negated = tuple(-x for x in L)
    assert _axis_angle_deg(mirrored, negated) < 1.5, (
        _axis_angle_deg(mirrored, negated))

    for side in ("Left", "Right"):
        assert sol[side]["root_rotation_deg"] == [0.0, 0.0, 0.0], side
        assert sol[side]["root_offset_mm"] == [0.0, 0.0, 0.0], side


def test_reorient_root_solves_but_its_two_sides_disagree():
    """THE DISCRIMINATOR, and the reason `curl_and_axis` is preferred.

    `reorient_root` also reaches 0.0000 mm with the gates intact, so on
    gap alone the two are indistinguishable. They are not
    indistinguishable on the HAND: it rotates the left thumb's rest
    frame by 27.4 deg and the right's by 66.6 deg -- a 2.43x asymmetry
    that would give Zyvrax two visibly different thumbs.

    Recorded as a MEASURED PROPERTY OF THIS SOLVE, not as a proof that
    the regime is unusable: the optimiser is a deterministic
    Nelder-Mead started per side, so the asymmetry may be two local
    minima rather than an inherent feature. Anyone reviving this regime
    should first try a mirror-constrained solve.
    """
    sol = _solutions("reorient_root")
    for side in ("Left", "Right"):
        assert sol[side]["solved_gap_mm"] == pytest.approx(0.0, abs=1e-6)

    def mag(v):
        return math.sqrt(sum(x * x for x in v))

    left = mag(sol["Left"]["root_rotation_deg"])
    right = mag(sol["Right"]["root_rotation_deg"])
    assert left > 1.0 and right > 1.0, (left, right)
    assert max(left, right) / min(left, right) > 2.0, (
        f"the two sides' root rotations are {left:.3f} and {right:.3f} deg; "
        f"if a mirror-constrained solve ever makes these agree, this "
        f"regime becomes a real alternative and Gary gets a choice to make")


def test_neither_surviving_solution_trades_away_an_opposition_gate():
    """`gate_constrained=True` is only worth something if a solution that
    broke a gate would be refused. Both survivors keep all three."""
    for regime in ("curl_and_axis", "reorient_root"):
        for side, r in _solutions(regime).items():
            row = _gate_row(r["opposition_facts"])
            assert all(row.values()), (regime, side, row,
                                       r["opposition_facts"])


# =====================================================================
# The merged number, and why a measurement is never just a digit
# =====================================================================

MEASUREMENTS = (REPO_ROOT / "contracts" / "hand-reference"
                / "zyvrax-hinge-measurements.json")

#: The two figures that were merged, and the value that merging produced.
#: CORRECTED 2026-09-04 by lane `zhr-adversarial`, from 43.9038.
#: `curl_plane_residual_mm` measured the plane through the ROOT, which is
#: the reachable plane only when the offset `c` is zero. On 0.9.0 it was
#: zero exactly; on 8.4.0 it is -59.351 mm, so the old figure was
#: 28.456524 mm wrong. The contradiction was visible inside one committed
#: file: a floor of 43.9038 recorded three lines above a gap of 15.4472
#: produced by the very regime the floor claimed to bound.
CURL_PLANE_BOUND_MM = 15.447238

#: What `curl_only` actually reaches. It equals the corrected bound to
#: four decimals BECAUSE THE SOLVER SITS EXACTLY ON ITS FLOOR -- which is
#: the strongest evidence available that the search is exact. The two
#: remain different quantities: one is what no curl can cross, the other
#: is what one optimiser reached.
CURL_ONLY_GAP_MM = 15.4472

#: The value the two were once merged into. Never a quantity.
NEVER_A_MEASUREMENT = "43.4472"

#: The superseded bound. Kept executable so it cannot quietly return.
SUPERSEDED_CURL_PLANE_BOUND_MM = 43.9038


def _measurements() -> dict:
    return json.loads(MEASUREMENTS.read_text(encoding="utf-8"))


def test_the_merged_number_appears_nowhere_as_a_measurement():
    """`43.4472` is not any quantity on this rig.

    It is `curl_plane_bound_mm` (43.9038, a PERPENDICULAR DISTANCE and an
    exact floor) merged with `curl_only_gap_mm` (15.4472, a SOLVED gap
    and an optimiser output). They share neither meaning, producer nor
    role, and one of them is a bound while the other is a result.

    Scanned across committed sources rather than one file, because the
    merge happened in prose and prose is where it would come back. The
    measurements record may name it, but only inside `invalid_values`.
    """
    roots = [REPO_ROOT / d for d in ("docs", "contracts", "factory", "tests",
                                     "blender_scripts", "schema")]
    offenders = []
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in (
                    ".md", ".json", ".py", ".txt"):
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if NEVER_A_MEASUREMENT not in text:
                continue
            # A FILE MAY NAME IT IN ORDER TO FORBID IT. The first version
            # of this guard could not tell "the value is 43.4472" from
            # "43.4472 is not a measurement", so it red-flagged the very
            # briefs that warn lanes off it. The test is SEMANTIC: naming
            # the number is allowed only where the same file also says,
            # in so many words, that it is not one.
            #
            # WHITESPACE IS NORMALISED FIRST, and that is not tidiness.
            # The second version of this guard failed on a brief that
            # said exactly the right thing -- "43.4472 is not a
            # measurement" -- because prose wraps at 79 columns and the
            # disclaimer straddled a newline. A guard that a line break
            # defeats is a guard that punishes the careful author and
            # passes the careless one.
            flat = " ".join(text.split())
            disclaimed = any(
                phrase in flat for phrase in (
                    "is not a measurement",
                    "NEVER_A_MEASUREMENT",
                    "invalid_values",
                    "SUPERSEDED",
                ))
            if disclaimed:
                continue
            offenders.append(str(path.relative_to(REPO_ROOT)))

    assert offenders == [], (
        f"{NEVER_A_MEASUREMENT} is not a measurement on this rig and must not "
        f"appear as one; found in {offenders}")


def test_the_two_figures_are_recorded_separately_and_never_collapsed():
    """Two fields, two definitions, two roles -- and a guard on both."""
    doc = _measurements()
    m = doc["measurements"]

    assert m["curl_plane_bound_mm"]["value"] == CURL_PLANE_BOUND_MM
    assert m["curl_only_gap_mm"]["value"] == CURL_ONLY_GAP_MM

    # THE SEPARATION IS NOW HARDER TO HOLD, AND MORE IMPORTANT.
    #
    # The corrected bound and the solved gap agree to four decimals,
    # because the solver reaches its floor exactly. So they can no longer
    # be told apart BY VALUE -- which is precisely when a careless author
    # collapses them into one field and calls it "the curl-plane gap".
    # They are separated by MEANING, and the meaning is what is asserted.
    assert m["curl_plane_bound_mm"]["kind"] == "perpendicular_distance"
    assert m["curl_only_gap_mm"]["kind"] == "solved_gap"
    assert (m["curl_plane_bound_mm"]["metric_definition"]
            != m["curl_only_gap_mm"]["metric_definition"])
    assert "coincides_in_value_with" in m["curl_plane_bound_mm"], (
        "the bound and the gap now agree numerically; the record must say "
        "so explicitly, or the next reader will assume one was copied "
        "from the other")

    # One is a floor, the other is not. That is the distinction that was lost.
    assert m["curl_plane_bound_mm"]["is_a_floor"] is True
    assert m["curl_only_gap_mm"]["is_a_floor"] is False
    assert m["curl_plane_bound_mm"]["kind"] != m["curl_only_gap_mm"]["kind"]

    # Neither may be reachable through a single generic name.
    blob = json.dumps(doc).lower()
    assert "curl_plane_gap" not in blob, (
        "'curl-plane gap' is the generic label that merged them once")

    # THE MERGE WAS NOT ARITHMETIC, and it matters that the guard says so.
    # 43.4472 is the OLD bound's integer part carrying the gap's decimals:
    # "43." from 43.9038 and "4472" from 15.4472. Subtracting them gives
    # 28.4566, a different number entirely. A guard that assumed the merge
    # was a subtraction would have been looking for the wrong string.
    assert (NEVER_A_MEASUREMENT
            == str(int(SUPERSEDED_CURL_PLANE_BOUND_MM)) + "."
            + str(CURL_ONLY_GAP_MM).split(".")[1])

    # Derived arithmetic between the two must not be recorded either --
    # they may not be differenced or midpointed into a third figure.
    #
    # THEIR SUM IS EXEMPT, and the reason is worth stating: the old bound
    # was |d| where d = (target - root) . axis, and the corrected bound is
    # |d - c|. With d and c of opposite sign those two sum to |c| exactly,
    # so 43.903762 + 15.447238 = 59.351 IS the plane offset and not a
    # merge. Asserting it positively below turns the coincidence into a
    # consistency check on the correction itself.
    for derived in (
            round(SUPERSEDED_CURL_PLANE_BOUND_MM - CURL_ONLY_GAP_MM, 4),
            round((SUPERSEDED_CURL_PLANE_BOUND_MM + CURL_ONLY_GAP_MM) / 2, 4)):
        assert str(derived) not in json.dumps(m), derived


def test_the_correction_is_arithmetically_self_consistent():
    """|d| + |d - c| == |c| when d and c have opposite signs.

    The old bound measured the plane through the root, |d|. The corrected
    bound measures the reachable plane, |d - c|. If the recorded offset
    does not close that identity, one of the three numbers is wrong and
    the correction has not actually been checked -- only asserted.
    """
    bound = _measurements()["measurements"]["curl_plane_bound_mm"]
    row = [r for r in _measurements()["superseded"]
           if r["field"] == "measurements.curl_plane_bound_mm"][0]
    c = bound["plane_offset_c_mm"]
    assert round(row["was"] + bound["value"], 6) == round(abs(c), 6), (
        "the superseded bound, the corrected bound and the plane offset "
        "do not close: "
        f"{row['was']} + {bound['value']} != |{c}|")


def test_the_superseded_bound_is_recorded_as_superseded_not_deleted():
    """A wrong number that is merely deleted comes back.

    43.9038 was quoted in briefs, notes, a plan and a memory index. The
    record must say what it was, what it is now, how large the error was
    and what caused it -- so the next reader who meets the old figure in
    an old document can tell that it was retired rather than lost.
    """
    doc = _measurements()
    rows = [r for r in doc.get("superseded", [])
            if r.get("field") == "measurements.curl_plane_bound_mm"]
    assert len(rows) == 1, "the correction must be recorded exactly once"
    row = rows[0]
    # The error is stated against the producer's UNROUNDED figure, not
    # against the rounded one everybody quoted. Both are recorded,
    # because a reader who meets 43.9038 in an old brief must be able to
    # find this row.
    assert row["was_as_quoted"] == SUPERSEDED_CURL_PLANE_BOUND_MM
    assert row["now"] == CURL_PLANE_BOUND_MM
    assert round(row["error_mm"], 6) == round(
        row["was"] - CURL_PLANE_BOUND_MM, 6)
    for key in ("why", "found_by", "superseded_utc"):
        assert row.get(key), key

    # The superseded value must not survive anywhere in the record as a
    # live measurement -- only inside this superseded block.
    live = json.dumps(doc["measurements"])
    assert str(SUPERSEDED_CURL_PLANE_BOUND_MM) not in live, (
        "the retired bound is still quoted among the live measurements")


def test_the_plane_offset_is_recorded_because_omitting_it_was_the_bug():
    """The correction is only durable if its cause is committed.

    The reachable plane is `(x - root) . axis = c`. Recording the bound
    without `c` is what made a floor that its own solver crossed.
    """
    bound = _measurements()["measurements"]["curl_plane_bound_mm"]
    assert "plane_offset_c_mm" in bound
    assert bound["plane_offset_c_mm"] != 0.0
    assert "DOES NOT PASS THROUGH THE ROOT" in bound["metric_definition"]


def test_every_measurement_carries_more_than_a_number():
    """Gary's requirement: metric definition, frame, pose, candidate
    identity, producer and provenance -- not just numbers.

    A digit with none of those is exactly what can be merged with
    another digit.
    """
    required = ("metric_definition", "coordinate_frame", "pose",
                "producer", "provenance", "unit", "kind")
    for name, row in _measurements()["measurements"].items():
        missing = [k for k in required if not row.get(k)]
        assert missing == [], (name, missing)
        prov = row["provenance"]
        assert "f2-tight" in prov["candidate"], (name, prov["candidate"])
        declared = prov.get("candidate_sha256") or ""
        assert len(declared) == 64, (
            name, declared,
            "a candidate is identified by its FULL sha256. This line "
            "used to assert only that the field was non-empty, while "
            "the fixture assertion earlier in this same file demanded "
            "64 characters. Both rows of the contract carried a "
            "16-character prefix through that asymmetry.")
        assert len(row["metric_definition"]) > 80, (
            name, "a definition short enough to forget is not a definition")


def test_the_record_refuses_to_gate_on_a_model_output():
    """Neither figure is the release gate. Ruling 5 is, measured pad to
    pad in Blender on the adopted candidate."""
    doc = _measurements()
    assert doc["authority"]["may_gate"] is False
    assert "5" in doc["authority"]["why"]
    assert "pad" in doc["authority"]["why"].lower()


def test_the_rig_bends_the_thumb_about_a_different_axis_than_it_aims_it():
    """THE DIVERGENCE, pinned from the rig's own probe.

    `bend_axes` records the local axis each digit is actually curled
    about. `thumb_bend_toward_palm_objective` records the axis elected
    when the thumb is aimed at the palm. On this candidate they are
    DIFFERENT AXES for the same bone:

        bend_axes.Thumb              Z   (the same axis and sign the
                                          Index, Middle and Little get)
        thumb_bend_toward_palm       X

    That is `hand_sweep._pose_digit_table` writing one local axis into
    every joint of every digit, against an objective that elects its own.
    Nothing that reads only the resulting gap could see it, and the
    transform that built this fixture dropped the field entirely.

    This test is here to FAIL when the two are reconciled -- at which
    point it should be replaced by one asserting they agree, and this
    docstring becomes the record of why.
    """
    doc = _measurements.__globals__["json"].loads(
        (REPO_ROOT / "tests" / "fixtures" / "motion"
         / "zyvrax-thumb-pinch-geometry-8.4.0.json").read_text(
            encoding="utf-8"))
    for side in ("Left", "Right"):
        rows = doc["sides"][side]
        curl = rows["bend_axes"]["Thumb"]["axis"]
        aim = rows["thumb_bend_toward_palm_objective"]["axis"]
        assert curl != aim, (
            f"{side}: the curl axis and the aim axis now agree ({curl}); "
            "the divergence this test records has been reconciled, so "
            "replace it with one asserting they match")

        # The thumb is curled about the SAME axis as the fingers, which
        # is the mechanism, not a coincidence.
        for digit in ("Index", "Middle", "Little"):
            assert rows["bend_axes"][digit]["axis"] == curl, (
                f"{side}/{digit} no longer shares the thumb's curl axis")


def test_the_curl_axis_mirrors_but_the_aim_axis_does_not():
    """A rotation axis is a pseudo-vector, so a mirrored pair should
    disagree in sign. The curl axis does. The aim axis does not.

    Left curl Z -1 / Right curl Z +1 -- mirrored, as an axis must be.
    Left aim X +1 / Right aim X +1 -- IDENTICAL across a mirror, which
    for a rotation axis is the componentwise-mirror mistake this
    campaign has already made once.
    """
    doc = _measurements.__globals__["json"].loads(
        (REPO_ROOT / "tests" / "fixtures" / "motion"
         / "zyvrax-thumb-pinch-geometry-8.4.0.json").read_text(
            encoding="utf-8"))
    left = doc["sides"]["Left"]
    right = doc["sides"]["Right"]

    assert (left["bend_axes"]["Thumb"]["sign"]
            == -right["bend_axes"]["Thumb"]["sign"]), (
        "the curl axis stopped mirroring")

    assert (left["thumb_bend_toward_palm_objective"]["sign"]
            == right["thumb_bend_toward_palm_objective"]["sign"]), (
        "the aim axis now mirrors; if that was fixed deliberately, this "
        "test records the old behaviour and should be updated")
