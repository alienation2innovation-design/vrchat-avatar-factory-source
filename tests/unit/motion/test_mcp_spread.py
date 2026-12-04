"""What `index_little_mcp_spread_mm` is worth, and what refutes it.

`z11-hand-shell` reported a contradiction: a palm measured 57.8529 mm
wide (Left) cannot contain knuckle centres 74.9426 mm apart, a
17.0897 mm shortfall, and the two hands disagreed by 11.1977 mm. That
was carried into `contracts/hand-topology/lord-zyvrax.json` reasoning
and into the running `z11-palm-shell` brief as a thing to resolve or
escalate.

THE CONTRADICTION IS NOT THERE. `mcp_outer_width_mm` is `max - min`
of a *nested* vertex selection, so raising `PALM_WEIGHT_FLOOR` can only
ever SHRINK it. It is a one-sided, low-biased estimator, and a
low-biased estimator can never prove that a spread is too wide. The
same record that carried 57.8529 also carried `floor_sweep`, and at
floor 0.00 -- 118 vertices instead of 8 -- the very same hand measures
97.1796 mm, which comfortably CONTAINS the 74.9426 mm spread.

Nothing here relaxes a gate or moves a bone. These tests establish, on
the real code paths and on the committed measured sweep:

  1. the selection really is nested, and the width really is monotone
     (so the bias direction is a theorem, not an opinion);
  2. the contradiction appears and disappears purely as a function of
     the weight floor, on one unchanged mesh;
  3. the bilateral disagreement collapses from 11.1977 mm to 0.6185 mm
     when the sample grows from 8/4 vertices to 118/116;
  4. the rig's bilateral agreement is a MIRROR IDENTITY and therefore
     corroborates nothing -- proved by running the real
     `skeleton.finger_bones` / `skeleton.mirror`;
  5. every candidate spread is quoted with its girth ceiling, and 66.0
     is girth-regressive;
  6. the ablation's own `invalidated_by` clause has not fired.

EVERY GATE-SHAPED TEST CARRIES A KNOWN-BAD, following the discipline
already set by `test_limb_instruments.py`: a suite that cannot fail
proves nothing, so each "the instrument says yes" is paired with "and
it says no to this", on the same code path.

Blender is not held by this lane. Nothing here opens a `.blend`; the
measured numbers are the committed evidence of runs that already
happened, recorded with their provenance beside them.
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import numpy as np
import pytest

from blender_scripts.authoring.lb_rig import skeleton
from blender_scripts.authoring.motion import limb_shell_probe as shell

REPO_ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = REPO_ROOT / "docs" / "r14" / "evidence" / "z-blender-1"
TOPOLOGY_CONTRACT = (REPO_ROOT / "contracts" / "hand-topology"
                     / "lord-zyvrax.json")

# ---------------------------------------------------------------------
# The measured evidence
# ---------------------------------------------------------------------

#: `palm_extent_sweep()` on the 8.1.0-pc-hand-shell candidate
#: `h2-claw.blend`, as run by `z11-hand-shell` and written to
#: `builds/_agents/z11-hand-shell/palm-h2.json` (schema
#: `af-hand-palm/1`, produced by `blender_scripts/authoring/hand/
#: handpalm.py`, runner record `logs/final-palm.json`, exit 0).
#:
#: `builds/` is gitignored, so the sweep is transcribed here rather
#: than read: this is the whole point of the finding and it must
#: survive the namespace. `docs/r14/ZYVRAX-MCP-SPREAD.md` carries the
#: same table in prose. Tuple is `(selected_in_slab, width_mm)`;
#: `None` means the knuckle slab was EMPTY at that floor.
MEASURED_FLOOR_SWEEP = {
    "Left": {
        "0.00": (118, 97.1796),
        "0.05": (34, 62.5399),
        "0.10": (8, 57.8529),
        "0.20": (0, None),
        "0.50": (0, None),
    },
    "Right": {
        "0.00": (116, 97.7981),
        "0.05": (24, 71.7823),
        "0.10": (4, 46.6552),
        "0.20": (0, None),
        "0.50": (0, None),
    },
}

#: Same record, same run: the depth reported beside each width.
MEASURED_FLOOR_SWEEP_DEPTH_MM = {
    "Left": {"0.00": 41.2046, "0.05": 29.9603, "0.10": 18.8621},
    "Right": {"0.00": 40.9333, "0.05": 29.2362, "0.10": 8.4785},
}

#: `index_little_mcp_spread_mm` on that same candidate, and on the
#: 8.0.0 limb candidate before it (`survey-base.json`). Unmoved.
MEASURED_SPREAD_MM = {"Left": 74.9426, "Right": 74.9425}

#: The floor the probe actually reports as `mcp_outer_width_mm`.
REPORTED_FLOOR = "0.10"

#: Girth ceilings, quoted -- NOT re-derived here. Source:
#: `docs/r14/ZYVRAX-HAND-TOPOLOGY.md` (the k=1.1246 / k=1.5577
#: derivation against the measured 2.3502 mm web-clearance
#: sufficiency baseline) and `docs/r14/ZYVRAX-HAND-SHELL.md` 8.2
#: (k_max = 0.9814 at a 66.0 mm spread). A spread is not a free
#: parameter; this table is why every candidate must quote one.
GIRTH_CEILING_BY_SPREAD_MM = {74.9426: 1.1246, 66.0: 0.9814}

#: What holding the measured slenderness through the length change
#: would require. Outside the feasible set at every spread in the band.
ISOMETRIC_GIRTH_REQUIREMENT = 1.5577

#: The digit lengths the spread ablation held fixed, and which its own
#: `invalidated_by` clause names. mm, Index / Middle / Little.
ABLATION_HELD_DIGIT_LENGTHS_MM = (49.5331, 67.1665, 57.2321)


def _floors_ascending(sweep):
    return sorted(sweep, key=float)


# ---------------------------------------------------------------------
# 1. The bias direction is a theorem: nesting, then monotonicity
# ---------------------------------------------------------------------

def _weights(values, group="LeftHand"):
    return [{group: v} for v in values]


def test_palm_indices_are_nested_as_the_weight_floor_rises():
    """A higher floor can only ever REMOVE vertices, never add one."""
    values = [0.0, 0.03, 0.07, 0.10, 0.15, 0.30, 0.60, 1.0]
    weights = _weights(values)
    floors = shell.PALM_FLOOR_SWEEP
    sets = [set(shell.palm_indices(weights, "LeftHand", f)) for f in floors]
    for lower, higher in zip(sets, sets[1:]):
        assert higher <= lower, (
            "palm_indices must be nested under a rising floor; "
            f"{higher - lower} appeared out of nowhere")
    # And it is a STRICT shrink here, so the test is not passing on
    # eight identical sets.
    assert sets[0] != sets[-1]
    assert len(sets[0]) == len(values)


def test_palm_indices_known_bad_a_non_nested_selector_is_detectable():
    """KNOWN-BAD: the nesting assertion above can actually fail.

    A band selector -- "weight in [floor, floor+0.2)" -- is a perfectly
    reasonable-looking selector that is NOT nested. If `palm_indices`
    were ever rewritten that way, the theorem this module rests on
    would evaporate, and the assertion above is what would catch it.
    """
    values = [0.0, 0.03, 0.07, 0.10, 0.15, 0.30, 0.60, 1.0]
    weights = _weights(values)

    def banded(floor):
        return {i for i, w in enumerate(weights)
                if floor <= w["LeftHand"] < floor + 0.2}

    sets = [banded(f) for f in shell.PALM_FLOOR_SWEEP]
    assert any(higher - lower
               for lower, higher in zip(sets, sets[1:])), (
        "the known-bad selector must be non-nested, otherwise this "
        "test is not exercising the property it claims to guard")


def test_palm_extent_width_cannot_grow_as_the_weight_floor_rises():
    """The real `palm_extent` over the real `palm_indices`, swept.

    `max - min` over a subset is `<=` `max - min` over its superset.
    Nesting therefore forces the reported width to be non-increasing in
    the floor, which is what makes `mcp_outer_width_mm` one-sided.
    """
    centroid, f, s, n = (0.0, 0.0, 0.0), (1, 0, 0), (0, 1, 0), (0, 0, 1)
    # y in metres; the widest vertices carry the LOWEST hand weight,
    # which is exactly the real situation at the knuckle row, where the
    # digit Proximal bones take the weight off the outer surface.
    points = [(0.0, y, 0.0) for y in
              (-0.050, -0.030, -0.010, 0.0, 0.010, 0.030, 0.050)]
    values = [0.02, 0.07, 0.15, 0.30, 0.15, 0.07, 0.02]
    weights = _weights(values)

    widths = []
    for floor in shell.PALM_FLOOR_SWEEP:
        idx = shell.palm_indices(weights, "LeftHand", floor)
        widths.append(shell.palm_extent(points, idx, centroid, f, s, n))

    seen = [w["width_mm"] for w in widths if w["width_mm"] is not None]
    assert seen == sorted(seen, reverse=True), (
        f"width must be non-increasing in the floor, got {seen}")
    assert seen == [pytest.approx(v) for v in (100.0, 60.0, 20.0, 0.0)]
    # And the slab does empty, exactly as it does on the real hand at
    # floors 0.20 and 0.50.
    assert widths[-1]["width_mm"] is None
    assert widths[-1]["n"] == 0


def test_palm_extent_known_bad_the_band_really_does_exclude():
    """KNOWN-BAD: a vertex outside the +/-8 mm slab must not count.

    If the band filter were dropped, the width above would be set by
    geometry nowhere near the knuckle plane and every number in this
    module would be measuring the wrong thing.
    """
    centroid, f, s, n = (0.0, 0.0, 0.0), (1, 0, 0), (0, 1, 0), (0, 0, 1)
    inside = [(0.0, -0.010, 0.0), (0.0, 0.010, 0.0)]
    far = inside + [(0.5, -0.500, 0.0), (0.5, 0.500, 0.0)]
    idx = list(range(len(far)))
    assert shell.palm_extent(far, idx, centroid, f, s, n)["n"] == 2
    assert shell.palm_extent(far, idx, centroid, f, s, n)["width_mm"] \
        == pytest.approx(20.0)


# ---------------------------------------------------------------------
# 2. The measured sweep, and the contradiction that is not there
# ---------------------------------------------------------------------

@pytest.mark.parametrize("side", ("Left", "Right"))
def test_the_measured_floor_sweep_is_monotone_on_both_hands(side):
    """The theorem above, confirmed on the real committed measurement."""
    sweep = MEASURED_FLOOR_SWEEP[side]
    widths = [sweep[f][1] for f in _floors_ascending(sweep)
              if sweep[f][1] is not None]
    counts = [sweep[f][0] for f in _floors_ascending(sweep)]
    assert widths == sorted(widths, reverse=True), widths
    assert counts == sorted(counts, reverse=True), counts
    assert widths[0] > widths[-1]


@pytest.mark.parametrize("side", ("Left", "Right"))
def test_the_palm_contradiction_is_an_artefact_of_the_weight_floor(side):
    """One mesh, one run: the contradiction is a function of the floor.

    At the floor the probe reports, the palm reads NARROWER than the
    knuckle spread it must contain -- the reported contradiction. At
    floor 0.00, on the same vertices of the same mesh, it reads WIDER.
    Nothing about the geometry changed between those two numbers.
    """
    sweep = MEASURED_FLOOR_SWEEP[side]
    spread = MEASURED_SPREAD_MM[side]

    reported = sweep[REPORTED_FLOOR][1]
    assert reported < spread, (
        "the reported contradiction must be reproducible from the "
        "recorded sweep, or this lane is arguing with nothing")

    full = sweep["0.00"][1]
    assert full > spread, (
        f"{side}: at floor 0.00 the palm slab measures {full} mm and "
        f"must CONTAIN the {spread} mm spread; the contract's "
        "mcp_topology requirement 4 is satisfied, not violated")

    # The population, not the mesh, is what changed.
    assert sweep[REPORTED_FLOOR][0] <= 8
    assert sweep["0.00"][0] >= 100


@pytest.mark.parametrize("side", ("Left", "Right"))
def test_mcp_outer_width_is_a_one_sided_low_biased_estimator(side):
    """So it can never establish that a spread is too WIDE.

    Every floor above zero reports at most what floor zero reports.
    A quantity that can only under-report is evidence for a lower
    bound and for nothing else -- in particular it cannot refute
    `index_little_mcp_spread_mm`, which is the use it was put to.
    """
    sweep = MEASURED_FLOOR_SWEEP[side]
    ceiling = sweep["0.00"][1]
    for floor in _floors_ascending(sweep):
        width = sweep[floor][1]
        if width is None or floor == "0.00":
            continue
        assert width <= ceiling, (floor, width, ceiling)
    # The true palm width at the MCP row is BRACKETED, and the spread
    # lies inside the bracket rather than outside it.
    assert sweep[REPORTED_FLOOR][1] < MEASURED_SPREAD_MM[side] < ceiling


def test_the_bilateral_disagreement_is_undersampling_not_anatomy():
    """11.1977 mm at 8-vs-4 vertices; 0.6185 mm at 118-vs-116.

    The authoring discipline is left authored, right an exact mirror.
    If the hands genuinely differed, the disagreement would not shrink
    by a factor of eighteen when the same instrument is allowed to see
    more of the same two meshes.
    """
    def gap(floor):
        left = MEASURED_FLOOR_SWEEP["Left"][floor][1]
        right = MEASURED_FLOOR_SWEEP["Right"][floor][1]
        return abs(left - right)

    sparse = gap(REPORTED_FLOOR)
    full = gap("0.00")
    assert sparse == pytest.approx(11.1977, abs=1e-4)
    assert full == pytest.approx(0.6185, abs=1e-4)
    assert full < 1.0 < 10.0 < sparse
    assert sparse / full > 15.0

    # The sample sizes move the opposite way, which is the mechanism.
    sparse_n = min(MEASURED_FLOOR_SWEEP[s][REPORTED_FLOOR][0]
                   for s in ("Left", "Right"))
    full_n = min(MEASURED_FLOOR_SWEEP[s]["0.00"][0]
                 for s in ("Left", "Right"))
    assert sparse_n <= 4 and full_n >= 100

    # Depth tells the same story on the same rows: the side with fewer
    # samples is smaller in BOTH dimensions, which anatomy would not do
    # and undersampling must.
    for dim in (MEASURED_FLOOR_SWEEP_DEPTH_MM,):
        assert dim["Right"][REPORTED_FLOOR] < dim["Left"][REPORTED_FLOOR]
        assert abs(dim["Right"]["0.00"] - dim["Left"]["0.00"]) < 1.0


# ---------------------------------------------------------------------
# 3. The rig's bilateral agreement is an identity, not corroboration
# ---------------------------------------------------------------------

def _spread_of(side, digits):
    """`|IndexProximal.head - LittleProximal.head|` in mm.

    Exactly `limb_shell_probe`'s `index_little_mcp_spread_mm`, computed
    through the real `skeleton.finger_bones`, which is what actually
    placed those two heads.
    """
    heads = {}
    for name, head, _tail in skeleton.finger_bones(side, digits):
        for slot in ("Index", "Little"):
            if name == f"{side}{slot}Proximal":
                heads[slot] = np.asarray(head, dtype=np.float64)
    return float(np.linalg.norm(heads["Index"] - heads["Little"]) * 1000.0)


def _random_left_digits(rng):
    out = []
    for slot in ("Index", "Middle", "Little"):
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        out.append({"slot": slot,
                    "base": list(rng.normal(size=3) * 0.05),
                    "direction": list(direction),
                    "length_m": float(rng.uniform(0.04, 0.07))})
    return out


def test_the_two_hands_agree_on_the_spread_by_construction():
    """`g1_armature.py` mirrors the LEFT digits to build the right.

    `skeleton.mirror` negates X, which is a reflection, which is an
    isometry -- so the right hand's Index-to-Little distance equals the
    left's IDENTICALLY, for any input whatsoever. The contract records
    the measured 74.9426 / 74.9425 agreement as "Bilaterally identical
    to 0.0001 mm", which reads as corroboration. It is a tautology and
    it corroborates nothing about where the knuckles are.
    """
    rng = np.random.default_rng(20260904)
    for _ in range(200):
        left = _random_left_digits(rng)
        right = [{**d,
                  "base": list(skeleton.mirror(d["base"])),
                  "direction": list(skeleton.mirror(d["direction"]))}
                 for d in left]
        assert _spread_of("Left", left) == pytest.approx(
            _spread_of("Right", right), abs=1e-9)


def test_known_bad_an_independently_measured_right_hand_would_disagree():
    """KNOWN-BAD: the identity above is not vacuous.

    If the right hand's digits were measured rather than mirrored, the
    two spreads would differ -- so the test above is detecting the
    mirror, not merely restating `a == a`.
    """
    rng = np.random.default_rng(20260904)
    left = _random_left_digits(rng)
    independent = _random_left_digits(rng)
    assert _spread_of("Left", left) != pytest.approx(
        _spread_of("Right", independent), abs=1e-3)


def test_the_spread_is_a_function_of_the_digit_bases_alone():
    """The circularity, executable.

    `finger_bones` puts `Proximal.head` AT `digit["base"]`, and
    `landmarks.digits()` is what supplies `base`. So the spread is a
    restatement of the landmark producer's output: it re-measures its
    own input and cannot check it. Length and direction move every
    other bone in the chain and leave the spread untouched.
    """
    rng = np.random.default_rng(7)
    left = _random_left_digits(rng)
    before = _spread_of("Left", left)

    perturbed = [{**d,
                  "length_m": d["length_m"] * 1.5577,
                  "direction": list(-np.asarray(d["direction"]))}
                 for d in left]
    assert _spread_of("Left", perturbed) == pytest.approx(before, abs=1e-9)

    # Moving a BASE, and only a base, is what moves it.
    moved = [dict(d) for d in left]
    moved[0]["base"] = list(np.asarray(moved[0]["base"]) + [0.01, 0, 0])
    assert _spread_of("Left", moved) != pytest.approx(before, abs=1e-6)


# ---------------------------------------------------------------------
# 4. A spread is not a free parameter: it is quoted with its ceiling
# ---------------------------------------------------------------------

def test_every_quoted_spread_carries_a_girth_ceiling():
    for spread, ceiling in GIRTH_CEILING_BY_SPREAD_MM.items():
        assert isinstance(ceiling, float) and ceiling > 0.0, spread


def test_66_is_girth_regressive_and_74_9426_is_not():
    """Electing 66.0 makes the fingers thinner than they are today.

    `k_max` is a multiplier on PRESENT girth, so a ceiling below 1.0
    means the present hand is already outside the feasible set. That is
    a visual regression, and this lane does not propose one.
    """
    assert GIRTH_CEILING_BY_SPREAD_MM[66.0] < 1.0
    assert GIRTH_CEILING_BY_SPREAD_MM[74.9426] > 1.0
    # Isometric girth is outside the feasible set at BOTH, so the
    # ceiling is a constraint on the redesign, not a licence.
    for ceiling in GIRTH_CEILING_BY_SPREAD_MM.values():
        assert ceiling < ISOMETRIC_GIRTH_REQUIREMENT


def test_the_proposed_election_is_the_only_gate_passing_non_regressive_rung():
    """The proposal, stated as a check rather than as a paragraph.

    Of the four ablated rungs, 57.0 and 62.0 FAIL both shipped gates.
    Of the two that pass, 66.0 is girth-regressive. Exactly one rung
    survives both filters, and it is the incumbent.
    """
    contract = json.loads(TOPOLOGY_CONTRACT.read_text(encoding="utf-8"))
    band = None
    for number in contract["features"][4]["numbers"]:
        if number["key"] == "index_little_mcp_spread_authoring_band_mm":
            band = number
    assert band is not None

    passing = [rung["spread_mm"] for rung in band["ablation"]
               if rung["verdict"] == "PASS/PASS"]
    assert sorted(passing) == [66.0, 74.94]

    survivors = [s for s in passing
                 if GIRTH_CEILING_BY_SPREAD_MM.get(
                     74.9426 if s == 74.94 else s, 0.0) >= 1.0]
    assert survivors == [74.94]


def test_the_ablation_invalidation_clause_has_not_fired():
    """The band is only valid while the digit lengths it held are true.

    `invalidated_by`: "ANY change to digit lengths. The ablation held
    them at the measured 49.5331/67.1665/57.2321." They are unchanged
    on the committed evidence, so the band stands TODAY -- and it stops
    standing the moment the 1.5577x redesign lands.
    """
    contract = json.loads(TOPOLOGY_CONTRACT.read_text(encoding="utf-8"))
    band = [n for n in contract["features"][4]["numbers"]
            if n["key"] == "index_little_mcp_spread_authoring_band_mm"][0]
    for length in ABLATION_HELD_DIGIT_LENGTHS_MM:
        assert f"{length}" in band["invalidated_by"]

    record = json.loads(
        (EVIDENCE / "p1_shell_current.json").read_text(encoding="utf-8"))
    digits = record["sides"]["Left"]["hand"]["digits"]
    measured = (digits["Index"]["bone_total_mm"],
                digits["Middle"]["bone_total_mm"],
                digits["Little"]["bone_total_mm"])
    assert measured == ABLATION_HELD_DIGIT_LENGTHS_MM

    # KNOWN-BAD: the check discriminates. The redesign targets are
    # 1.5577x these, and it must not read those as unchanged.
    redesign = tuple(round(v * ISOMETRIC_GIRTH_REQUIREMENT, 4)
                     for v in ABLATION_HELD_DIGIT_LENGTHS_MM)
    assert redesign != ABLATION_HELD_DIGIT_LENGTHS_MM


# ---------------------------------------------------------------------
# 5. The 50.0 mm unit conflict, settled by a measurement that existed
# ---------------------------------------------------------------------

def test_the_full_width_reading_of_50mm_is_refuted_by_measurement():
    """`decisions_required#palm_mcp_width_unit`, answerable now.

    r11 5.1 contradicts itself: 50.0 mm as a HALF-EXTENT means a
    100.0 mm full width, as a FULL width it means 50.0 mm. The contract
    could only call the full-width reading "GEOMETRICALLY IMPOSSIBLE"
    by argument. The floor-0.00 sweep measures it: the MCP slab is
    97.1796 mm (L) / 97.7981 mm (R) across.

    This lane does not APPLY that resolution -- `decision_owner` is the
    Lead and `contracts/` is not ours -- it records that the evidence
    now exists and which way it points.
    """
    contract = json.loads(TOPOLOGY_CONTRACT.read_text(encoding="utf-8"))
    target = [n for n in contract["features"][5]["numbers"]
              if n["key"] == "palm_mcp_width_target_mm"][0]
    assert target["classification"] == "CONFLICTED"
    assert target["value"] == 50.0

    for side in ("Left", "Right"):
        measured = MEASURED_FLOOR_SWEEP[side]["0.00"][1]
        spread = MEASURED_SPREAD_MM[side]
        # The true palm width at the MCP row is bracketed below by the
        # bone spread and above by the whole-slab extent.
        assert spread < measured
        full_width_reading, half_extent_reading = 50.0, 100.0
        assert full_width_reading < spread, (
            "the 50.0 full-width reading is below the bone spread "
            "itself, so it is refuted by measurement and not merely "
            "by argument")
        assert abs(half_extent_reading - measured) / measured < 0.03


def test_the_contract_still_records_mcp_outer_width_as_unmeasured():
    """Provenance guard: this is what the proposal is against.

    If the Lead applies `proposed/contracts/hand-topology/
    lord-zyvrax.json`, this test is the one that should be updated in
    the same commit -- deliberately, so the two cannot drift apart
    silently.
    """
    contract = json.loads(TOPOLOGY_CONTRACT.read_text(encoding="utf-8"))
    width = [n for n in contract["features"][5]["numbers"]
             if n["key"] == "mcp_outer_width_mm"][0]
    assert width["value"] is None
    assert width["classification"] == "UNMEASURED"
    assert "has never been run" in width["why_unmeasured"]


def test_the_contract_requirement_needs_a_floor_to_be_testable():
    """mcp_topology requirement 4 names a quantity, not a floor.

    "mcp_outer_width_mm > index_little_mcp_spread_mm, strictly, for any
    spread" is TRUE of the surface and UNTESTABLE as written, because
    the reported `mcp_outer_width_mm` is floor-dependent and the
    requirement does not say which floor. It reads FAIL at 0.10 and
    PASS at 0.00 on one unchanged mesh.
    """
    contract = json.loads(TOPOLOGY_CONTRACT.read_text(encoding="utf-8"))
    requirement = contract["features"][5]["requirements"][3]
    assert "mcp_outer_width_mm > index_little_mcp_spread_mm" in requirement
    assert "PALM_WEIGHT_FLOOR" not in requirement
    assert "floor" not in requirement.lower()

    verdicts = {
        floor: MEASURED_FLOOR_SWEEP["Left"][floor][1]
        > MEASURED_SPREAD_MM["Left"]
        for floor in ("0.00", REPORTED_FLOOR)}
    assert verdicts == {"0.00": True, REPORTED_FLOOR: False}


# ---------------------------------------------------------------------
# 6. The proposal is a complete, loadable replacement
# ---------------------------------------------------------------------

PROPOSED = (REPO_ROOT / "builds" / "_agents" / "z12-mcp-spread"
            / "proposed" / "contracts" / "hand-topology"
            / "lord-zyvrax.json")


@pytest.mark.skipif(not PROPOSED.exists(),
                    reason="proposal lives in the gitignored output "
                           "namespace; present in the lane, absent "
                           "after integration")
def test_the_proposed_contract_is_a_complete_valid_replacement():
    """Not a patch, not a fragment: the whole file, and it still loads.

    Every top-level key of the live contract survives, the schema id is
    unchanged, and the version is bumped -- so the Lead can apply it by
    copying it over, which is the only mechanism a worker is allowed to
    offer for a path it does not own.
    """
    live = json.loads(TOPOLOGY_CONTRACT.read_text(encoding="utf-8"))
    proposed = json.loads(PROPOSED.read_text(encoding="utf-8"))

    assert proposed["schema"] == live["schema"]
    assert proposed["contract_id"] == live["contract_id"]
    assert set(live).issubset(set(proposed))
    assert len(proposed["features"]) == len(live["features"])
    for old, new in zip(live["features"], proposed["features"]):
        assert old["feature"] == new["feature"]
    assert proposed["version"] != live["version"]

    # The four numbers this lane actually changes, and nothing silently
    # promoted: the spread stays a MEASURED_STATE and does not become
    # an authority.
    spread = [n for n in proposed["features"][4]["numbers"]
              if n["key"] == "index_little_mcp_spread_mm"][0]
    assert spread["value"] == {"Left": 74.9426, "Right": 74.9425}
    assert spread["role"] == "MEASURED_STATE"
    assert spread["not_independent_of"]

    width = [n for n in proposed["features"][5]["numbers"]
             if n["key"] == "mcp_outer_width_mm"][0]
    assert width["classification"] != "UNMEASURED"
    assert width["floor_sweep_mm"]

    # Vocabulary discipline: no invented tokens. The five classes are
    # defined by the contract itself, so this reads them rather than
    # restating them -- and it must actually check something.
    allowed = set(live["classification_vocabulary"]["classes"])
    assert len(allowed) == 5
    checked = 0
    for feature in proposed["features"]:
        for number in feature.get("numbers", []):
            if "classification" in number:
                assert number["classification"] in allowed, number["key"]
                checked += 1
    assert checked >= 20

    # `grounding_kind` is legitimately null on a number with no value
    # to ground -- the live contract already does that for
    # mcp_outer_depth_mm -- so only non-null kinds are vocabulary.
    kinds = set(live["classification_vocabulary"]["grounding_kind"])
    for feature in proposed["features"]:
        for number in feature.get("numbers", []):
            kind = number.get("grounding_kind")
            if kind is None:
                continue
            for part in str(kind).split("+"):
                assert part in kinds, number["key"]


def test_no_bone_was_moved_and_no_threshold_was_tuned():
    """The lane's own scope guard, asserted rather than promised.

    This module measures and proposes. If it ever grows an import that
    can write geometry, or starts redefining a gate limit, this fails.
    """
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))

    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "bpy" not in imported, imported

    # Parsed, not grepped: a substring scan of this file matches its
    # own guard list and passes for the wrong reason.
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert "bpy" not in names

    # Nothing here assigns to a bone. `skeleton.finger_bones` RETURNS
    # tuples; this module never writes one back.
    targets = {t.attr for node in ast.walk(tree)
               if isinstance(node, ast.Assign)
               for t in node.targets if isinstance(t, ast.Attribute)}
    assert not targets & {"head", "tail", "head_local", "tail_local"}

    # The gate limits are READ from the contract, never restated here.
    contract = json.loads(TOPOLOGY_CONTRACT.read_text(encoding="utf-8"))
    band = [n for n in contract["features"][4]["numbers"]
            if n["key"] == "index_little_mcp_spread_authoring_band_mm"][0]
    assert band["gates"] == {"distal_digit_gap": "ge 5.0 mm",
                             "posed_cross_digit_aspect": "le 25.0"}
    assert math.isclose(band["value"][0], 66.0)
    assert math.isclose(band["value"][1], 74.9426)
