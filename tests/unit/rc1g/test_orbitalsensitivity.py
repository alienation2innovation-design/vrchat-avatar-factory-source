"""AF-RC1G WAVE G / LANE D — the tests that make the refusals FACTS.

This lane emits three `CORRECTION_BOUNDS` entries and refuses eight
targets and one whole knob. Every one of those decisions is a claim
about the candidate mesh, so the load-bearing tests here are the ones
that would fail if a claim were wrong:

  * `test_variant_matches_apply_correction` — the variant writer this
    module owns produces a region set BYTE-IDENTICAL to the one
    `corrections.apply_correction` writes for the same knob and
    fraction. Without it, every sensitivity below is measured on a
    knob nobody else uses.
  * `test_eye_aperture_height_retessellates` — the height knob's
    refusal is structural, and the structure is a changing head vertex
    count. If the builder ever made it continuous this test fails and
    the refusal has to be revisited, which is the correct outcome.
  * `test_brow_ridge_is_flat` — the brow refusal is a GEOMETRY finding,
    so the geometry is measured rather than the prose quoted.
  * `test_reselection_limit_is_per_carrier` — the bug this module was
    written through: a limit taken over ALL orbital anchors bounds a
    canthi-only carrier by the flip of an apex it never reads.
  * `test_planning_refuses_a_sign_disagreement` — a knob whose two
    views disagree about direction has no direction, and the refusal
    is exercised on synthetic data rather than hoped for.

The slow group is deliberately small. One real probe proves the
harness re-derives the frozen champion hash; one three-point sweep
proves the null control is exact. The production sweep is 56 builds
and lives in `result.json`, not in the suite.
"""

from __future__ import annotations

import json

import pytest

from factory.rc1 import corrections as X
from factory.rc1.corrections import MeasurementSystem
from factory.rc1g import orbitalresidual as orb
from factory.rc1g import orbitalsensitivity as os_
from factory.rc1g import refcamera as rc
from factory.rc1g.contracts import VIEW_ORDER, ViewId

RESTRICTED = ViewId.SHEET_THREE_QUARTER.value


@pytest.fixture(scope="module", autouse=True)
def _relocate_the_namespace(tmp_path_factory):
    """Move the JAIL, do not escape it.

    This module wrote into `builds/_agents/rc1g-orbital-sensitivity/`
    -- a finished lane's evidence namespace -- on every run: `sandbox`
    rmtree'd and rebuilt `_test/<test name>/` and `swept` built a whole
    variant tree under `variants-test/`. `builds/` is gitignored, so
    nothing could report it.

    The `sandbox` docstring below makes a correct argument that must be
    preserved: it does not use `tmp_path` because `variant_region_set`
    calls `guard_write`, and a test that wrote outside the namespace
    would be testing a jail with a hole in it. Passing `tmp_path` while
    leaving `OUTPUT_NAMESPACE` where it is would do exactly that.

    So the namespace ITSELF is relocated for the module. `guard_write`
    still jails every write, and now jails them somewhere disposable --
    the jail is intact, the evidence is untouched, and the argument the
    original fixture makes still holds line for line.
    """
    root = tmp_path_factory.mktemp("rc1g-orbital-sensitivity")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(os_, "OUTPUT_NAMESPACE", root)
        yield root


@pytest.fixture
def sandbox(request):
    """A scratch directory INSIDE this lane's output namespace.

    Not `tmp_path`, and that is the point: `variant_region_set` calls
    `guard_write`, so even the suite cannot make this module write
    outside the namespace. A test that needed `tmp_path` would be a
    test of a jail with a hole in it.
    """
    import shutil
    path = (os_.OUTPUT_NAMESPACE / "_test"
            / request.node.name.replace("/", "_")[:80])
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


# =====================================================================
# The variant writer is the applier, proved rather than promised
# =====================================================================


@pytest.mark.parametrize("knob", os_.KNOBS)
@pytest.mark.parametrize("fraction", (-0.17, -0.05, 0.0, 0.11))
def test_variant_matches_apply_correction(sandbox, knob, fraction):
    """Byte-identical to the wired applier, on every knob and sign.

    `apply_correction` takes a PLANNED correction carrying the very
    sensitivity this lane measures, so it cannot be used to BUILD the
    variants without putting a fabricated number inside a measurement.
    It can be used to CHECK them, which is what happens here.
    """
    mine = sandbox / "mine"
    theirs = sandbox / "theirs"
    os_.variant_region_set(mine, knob, fraction,
                           source_dir=os_.CANONICAL_REGION_DIR)
    X.apply_correction(os_.CANONICAL_REGION_DIR, theirs, {
        "region_file": os_.REGION_FILE,
        "knob": knob,
        "applied_fraction": fraction,
        "target": "unused-by-the-writer",
        "measurement_system": MeasurementSystem.RC1_PRIOR.value,
        "sensitivity": 1.0,
        "observed": 1.0,
        "band": [0.0, 2.0],
    })
    names = sorted(p.name for p in mine.iterdir())
    assert names == sorted(p.name for p in theirs.iterdir())
    for name in names:
        assert (mine / name).read_bytes() == (theirs / name).read_bytes(), \
            f"{name} differs from the wired applier's output"


def test_variant_touches_exactly_one_file(sandbox):
    written = os_.variant_region_set(sandbox / "v", "eye_aperture_width",
                                     -0.10)
    assert written["files_changed"] == ["orbital.json"]
    for name in sorted(p.name for p in sandbox.joinpath("v").iterdir()):
        canonical = (os_.CANONICAL_REGION_DIR / name).read_bytes()
        got = (sandbox / "v" / name).read_bytes()
        if name == "orbital.json":
            assert got != canonical
        else:
            assert got == canonical


def test_variant_scales_only_its_own_scalar(sandbox):
    os_.variant_region_set(sandbox / "v", "eye_aperture_width", 0.25)
    before = json.loads((os_.CANONICAL_REGION_DIR / "orbital.json")
                        .read_text(encoding="utf-8"))
    after = json.loads((sandbox / "v" / "orbital.json")
                       .read_text(encoding="utf-8"))
    eye_before = before["landmarks"]["EYE"]
    eye_after = after["landmarks"]["EYE"]
    assert eye_after["aperture_width"] == pytest.approx(
        eye_before["aperture_width"] * 1.25)
    for key in sorted(eye_before):
        if key == "aperture_width":
            continue
        assert eye_after[key] == eye_before[key], key
    assert after["sections"] == before["sections"]
    assert after["levels"] == before["levels"]
    assert after["targets"] == before["targets"]


def test_variant_refuses_the_canonical_set():
    with pytest.raises(os_.OrbitalSensitivityError):
        os_.variant_region_set(os_.CANONICAL_REGION_DIR,
                               "eye_aperture_width", -0.1)


def test_variant_refuses_an_unknown_knob(sandbox):
    """`brow_lift` is a real orbital parameter — in a DIFFERENT region
    set, with no applier, already pinned inert. Naming it here must
    fail loudly rather than silently write a file nothing reads."""
    assert "brow_lift" not in json.loads(
        (os_.CANONICAL_REGION_DIR / "orbital.json")
        .read_text(encoding="utf-8")).get("params", {})
    with pytest.raises(os_.OrbitalSensitivityError):
        os_.variant_region_set(sandbox / "v", "brow_lift", -0.1)


def test_brow_lift_lives_elsewhere_and_moves_nothing():
    """The brow's strongest evidence has nothing to drive.

    `tests/unit/v2/test_feline_head2_regions.py` already pins
    `brow_lift` in `INERT_KNOBS`; that module is not importable from
    here, so the fact is re-measured rather than cited across a
    package boundary. Two builds, and the vertices must be identical.
    """
    import sys
    scripts = str(os_.REPO_ROOT / "blender_scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    head_params = (os_.REPO_ROOT / "blender_scripts" / "builder" / "v2"
                   / "data" / "feline_head" / "orbital.json")
    assert "brow_lift" in json.loads(
        head_params.read_text(encoding="utf-8"))["params"]

    from builder.v2 import beeruz_assembly, feline_head2
    base = beeruz_assembly.build_beeruz_avatar(
        head_module=feline_head2, with_weights=False)["verts"]
    lifted = beeruz_assembly.build_beeruz_avatar(
        head_module=feline_head2, head_params={"brow_lift": 1.2},
        with_weights=False)["verts"]
    assert lifted == base, (
        "brow_lift now moves geometry. That may be correct, but this "
        "lane's brow refusal rests on it moving nothing and must be "
        "re-measured")
    assert os_.brow_refusal()["brow_lift_is_pinned_inert_upstream"]


def test_variant_refuses_outside_the_output_namespace(tmp_path):
    """`tmp_path` is outside the namespace, so the jail must be
    explicit about which calls it lets through."""
    with pytest.raises(os_.OrbitalSensitivityError):
        os_.guard_write(tmp_path / "anywhere")
    inside = os_.OUTPUT_NAMESPACE / "variants" / "x"
    assert os_.guard_write(inside) == inside.resolve()


def test_write_report_is_jailed(tmp_path):
    with pytest.raises(os_.OrbitalSensitivityError):
        os_.write_report(tmp_path / "result.json", report={})


# =====================================================================
# The brow — a geometry finding, measured
# =====================================================================


def test_brow_ridge_is_flat():
    flat = os_.brow_flatness()
    assert flat["grid_rows"], "the brow set resolved to no grid row"
    for label, row in flat["grid_rows"].items():
        assert row["flat"], f"row {label} is no longer flat"
        assert len(row["distinct_z"]) == 1, label
    for side in ("L", "R"):
        assert flat[side]["tie_width_at_highest"] > 1, (
            f"'highest point of the brow' now selects a unique vertex "
            f"on the {side} side; the refusal must be revisited")


def test_brow_rows_are_at_different_heights():
    """Flat is about RELIEF WITHIN a row, not about the set's extent.

    Without this the finding could be misread as "the brow has no
    height at all", which is false and would send the Lead after the
    wrong builder change.
    """
    flat = os_.brow_flatness()
    assert len(flat["distinct_z_whole_set"]) > 1
    assert flat["L"]["z_extent"] > 0.0


def test_the_three_brow_targets_stay_refused():
    refusal = os_.brow_refusal()
    assert set(refusal["targets_refused"]) == {
        "brow_to_eye_over_lower_face_height_l",
        "brow_to_eye_over_lower_face_height_r",
        "brow_width_over_head_height"}
    assert refusal["no_tie_break_authored"] is True
    assert refusal["kind"] == "CANDIDATE_GEOMETRY_FINDING"


def test_brow_peak_is_still_unpaired_upstream():
    """The refusal is downstream of a frozen record; if that record
    ever changed, this lane's refusal would be stale."""
    assert "brow_peak.L" in rc.UNPAIRED
    assert "brow_peak.R" in rc.UNPAIRED


# =====================================================================
# The certification is READ from the instrument, never invented
# =====================================================================


@pytest.fixture(scope="module")
def cert():
    return os_.certification()


def test_certified_pairs_come_from_the_instrument(cert):
    assert cert["certified_pairs_unrestricted"] == 19
    allowed = {orb.Verdict.NON_CIRCULAR.value,
               orb.Verdict.NON_CIRCULAR_UNREACHABLE.value}
    for pair in cert["pairs"]:
        assert pair["verdict"] in allowed
        assert pair["quantity"] in orb.QUANTITIES


def test_profile_contributes_no_certified_pair(cert):
    """Transverse orbital spans in profile are DEPTHS. If one ever
    appeared here the axis-semantics guard would have been bypassed."""
    assert not [p for p in cert["pairs"]
                if p["view"] == ViewId.SHEET_PROFILE.value]


def test_certified_views_excludes_the_restricted_view_by_default(cert):
    for quantity in sorted(orb.QUANTITIES):
        assert RESTRICTED not in os_.certified_views_of(cert, quantity)


def test_the_slant_carrier_is_certified_nowhere(cert):
    """`eye_slant_deg` is refused because its only roll-invariant
    carrier came back CONFOUNDED_BY_POSE, not because nobody looked."""
    assert os_.certified_views_of(cert, "canthal_slant_sum_deg",
                                  include_restricted=True) == []


def test_eyes_group_is_not_ablatable_and_the_floor_is_not_lowered():
    floor = orb.correspondence_floor()
    for view in VIEW_ORDER:
        groups = orb.group_leave_out(view)
        assert groups["eyes"]["verdict"] == "REFUSED_BELOW_FLOOR"
    assert orb.correspondence_floor() == floor
    assert floor == rc.MIN_CORRESPONDENCE_WEIGHT


def test_strength_is_not_levelled_up():
    """The eyes can never reach the strong label, whatever a blind
    entry claims for another region."""
    blind = {"sheet_front": {"eyes": {"available": False},
                             "brow": {"available": True}}}
    assert os_.strength_of("eyes", blind) is \
        os_.EvidenceStrength.ALGEBRAIC_PLUS_LOO
    assert os_.strength_of("brow", blind) is \
        os_.EvidenceStrength.OUT_OF_SAMPLE_REFIT
    assert os_.strength_of("eyes", None) is \
        os_.EvidenceStrength.ALGEBRAIC_PLUS_LOO


# =====================================================================
# The planning rule, on synthetic responses
# =====================================================================


def _per_view(**views):
    return {name: {"sensitivity": value, "restricted_diagnostic":
                   name == RESTRICTED}
            for name, value in views.items()}


def test_planning_takes_the_smallest_magnitude_with_its_sign():
    got = os_.planning_figure(_per_view(sheet_front=-1.4,
                                        sheet_closeup=-0.9))
    assert got["planning"] == -0.9
    assert got["planning_view"] == "sheet_closeup"
    assert got["sign_stable"] is True


def test_planning_ignores_the_restricted_view_even_when_smallest():
    got = os_.planning_figure({
        "sheet_front": {"sensitivity": 0.9,
                        "restricted_diagnostic": False},
        RESTRICTED: {"sensitivity": 0.1,
                     "restricted_diagnostic": True}})
    assert got["planning"] == 0.9
    assert got["views_used"] == ["sheet_front"]


def test_planning_refuses_a_sign_disagreement():
    got = os_.planning_figure(_per_view(sheet_front=+0.8,
                                        sheet_closeup=-0.7))
    assert got["sign_stable"] is False


def test_planning_with_no_usable_view():
    got = os_.planning_figure({RESTRICTED: {"sensitivity": 2.0,
                                            "restricted_diagnostic": True}})
    assert got["planning"] is None


# =====================================================================
# The bound
# =====================================================================


def test_declared_band_is_read_from_the_region_file():
    band = os_.declared_band_mm("eye_aperture_width")
    region = json.loads((os_.CANONICAL_REGION_DIR / "orbital.json")
                        .read_text(encoding="utf-8"))
    assert band["band_mm"] == region["targets"]["eye_aperture_width_mm"]
    assert band["value_mm"] == pytest.approx(
        region["landmarks"]["EYE"]["aperture_width"] * 1000.0)
    # the ceiling is reachable inside a fraction validate calls green,
    # which is exactly why the bound may not come from validate alone
    assert 0.0 < band["fraction_at_band_high"] < 0.35


def test_anatomy_check_guards_only_the_lower_edge():
    """Measured, not assumed: if `validate` ever grew an upper check
    the bound's second leg would be redundant and should be dropped."""
    import sys
    scripts = str(os_.REPO_ROOT / "blender_scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from builder.v2 import feline_anatomy
    names = [c["name"] for c in feline_anatomy.validate()]
    assert "eye_aperture_large" in names
    assert not [n for n in names if "aperture_small" in n
                or "aperture_height" in n]


def test_reselection_limit_is_per_carrier(swept):
    """The bug this module was written through.

    Over ALL orbital anchors the first negative flip is
    `eye_apex_upper.*`. `eye_width_over_interocular_l` is built from
    two canthi and two eye centres and never reads an apex, so that
    flip is not its limit — and a bound taken from it would be tighter
    than the mesh justifies for no reason the measurement supports.
    """
    every = os_.discrete_reselection(swept, "eye_aperture_width")
    reads = orb.quantity_landmarks("eye_width_over_interocular_l")
    mine = os_.discrete_reselection(swept, "eye_aperture_width", reads)
    assert set(mine["landmarks_considered"]) <= set(reads)
    assert "eye_apex_upper.L" not in mine["landmarks_considered"]
    flipped = {name for names in every["vertex_changed_at"].values()
               for name in names}
    assert "eye_apex_upper.L" in flipped
    mine_flipped = {name for names in mine["vertex_changed_at"].values()
                    for name in names}
    assert "eye_apex_upper.L" not in mine_flipped


def test_the_limit_is_the_last_clean_fraction_not_the_first_flipped():
    """A bound set AT the flip is a bound set on contaminated data."""
    swept = {"knobs": {"k": {}}}
    for fraction, vertex in ((-0.2, 9), (-0.1, 7), (0.0, 7), (0.1, 7),
                             (0.2, 8)):
        swept["knobs"]["k"][repr(fraction)] = {
            "fraction": fraction,
            "probe": {"selected_vertices": {
                "a": {"vertex": vertex, "pool_size": 4}}}}
    got = os_.discrete_reselection(swept, "k")
    assert got["first_flip_negative"] == -0.2
    assert got["last_clean_negative"] == -0.1
    assert got["first_flip_positive"] == 0.2
    assert got["last_clean_positive"] == 0.1


# =====================================================================
# The report's own arithmetic
# =====================================================================


def _response(base, points):
    return {"knobs": {"k": {
        repr(f): {"fraction": f, "for_sensitivity": f != 0.0,
                  "probe": {"quantities": {"v": {"q": value}}}}
        for f, value in points}},
        "baseline": {"quantities": {"v": {"q": base}}}}


def test_sensitivity_is_ratio_fraction_per_knob_fraction():
    """+0.95 must mean 'a +10% knob move raises it 9.5% of itself'."""
    swept = _response(2.0, [(-0.1, 2.0 * (1 - 0.095)), (0.0, 2.0),
                            (0.1, 2.0 * (1 + 0.095))])
    got = os_.quantity_response(swept, "k", "q", "v")
    assert got["sensitivity"] == pytest.approx(0.95)
    assert got["monotone"] is True
    assert got["null_control_exact"] is True


def test_a_step_in_the_response_is_reported_as_non_monotone():
    swept = _response(1.0, [(-0.1, 0.9), (0.0, 1.0), (0.1, 1.1),
                            (0.2, 0.7)])
    assert os_.quantity_response(swept, "k", "q", "v")["monotone"] is False


def test_null_control_that_drifts_is_caught():
    swept = _response(1.0, [(0.0, 1.0000001), (0.1, 1.1)])
    assert os_.quantity_response(swept, "k", "q",
                                 "v")["null_control_exact"] is False


def test_correction_bounds_entry_refuses_a_refused_row():
    row = {"target": "t", "knob": "eye_aperture_width",
           "verdict": os_.KnobVerdict.REFUSED_NON_MONOTONE.value}
    with pytest.raises(os_.OrbitalSensitivityError):
        os_.correction_bounds_entry(row, {})


# =====================================================================
# This lane wires nothing and moves nothing
# =====================================================================


def test_corrections_table_is_not_edited_by_this_lane():
    """The entries are emitted AS DATA. If one of them ever appears in
    `CORRECTION_BOUNDS` it was the LEAD who put it there, and this
    test is the record that the worker did not."""
    for target in ("eye_width_over_head_height_l",
                   "eye_width_over_head_height_r",
                   "eye_spacing_over_head_height"):
        assert (MeasurementSystem.RC1G_PIXEL, target) \
            not in X.CORRECTION_BOUNDS


def test_the_blocked_entry_is_still_blocked_upstream():
    """This lane produces the evidence to unblock it; it does not
    unblock it."""
    assert (MeasurementSystem.RC1G_PIXEL,
            "eye_width_over_head_height_l") in X.BLOCKED


def test_geometry_is_unchanged():
    got = os_.geometry_unchanged()
    assert got["unchanged"] is True
    assert got["built"] == os_.GEOMETRY_HASH


def test_the_module_declares_its_borrows():
    for name in os_.BORROWED_PRIVATE_NAMES:
        module, attribute = name.split(".")
        assert module == "orbitalresidual"
        assert hasattr(orb, attribute), name


# =====================================================================
# The slow group — one real probe, one three-point sweep
# =====================================================================


def test_a_baseline_probe_rederives_the_champion_hash():
    """The harness measures the frozen champion, not something near
    it. Quoting the hash would prove nothing; building it does."""
    measured = os_.probe(None)
    assert measured["geometry_hash"] == os_.GEOMETRY_HASH
    assert measured["using_candidate_regions"] is False


@pytest.fixture(scope="module")
def swept():
    """Three builds: the null control and one probe each way.

    Deliberately not the production sweep, which is 56 builds and is
    recorded in `result.json`. This one exists to exercise the
    plumbing on real geometry.
    """
    return os_.sweep(knobs=("eye_aperture_width", "eye_aperture_height"),
                     fractions=(-0.1, 0.1), bound_fractions=(),
                     work_dir=os_.OUTPUT_NAMESPACE / "variants-test")


def test_the_null_variant_is_exactly_the_baseline(swept):
    """A built f=0.000 variant that differed from the baseline would
    make every sensitivity in this lane noise."""
    for knob in os_.KNOBS:
        null = swept["knobs"][knob][repr(0.0)]["probe"]
        assert null["using_candidate_regions"] is True
        assert null["geometry_hash"] == swept["baseline"]["geometry_hash"]
        for view in swept["baseline"]["quantities"]:
            assert null["quantities"][view] == \
                swept["baseline"]["quantities"][view], view


def test_eye_aperture_width_does_not_retessellate(swept):
    counts = {row["probe"]["head_vertex_count"]
              for row in swept["knobs"]["eye_aperture_width"].values()}
    assert len(counts) == 1


def test_eye_aperture_height_retessellates(swept):
    """The height knob's refusal, as a fact about the builder.

    If this ever fails the builder has been changed to keep the rim
    resolution fixed, and the refusal in `result.json` must be
    re-measured rather than carried forward.
    """
    counts = {row["probe"]["head_vertex_count"]
              for row in swept["knobs"]["eye_aperture_height"].values()}
    rims = {row["probe"]["eye_rim_vertex_count"]
            for row in swept["knobs"]["eye_aperture_height"].values()}
    assert len(counts) > 1, counts
    assert len(rims) > 1, rims


def test_the_width_knob_moves_the_certified_carrier(swept, cert):
    """The lane's headline, on real builds: the gain that Wave F
    measured through the circular score survives the non-circular one,
    monotone and sign-stable in both certified views."""
    for view in os_.certified_views_of(cert, "eye_width_over_interocular_l"):
        got = os_.quantity_response(swept, "eye_aperture_width",
                                    "eye_width_over_interocular_l", view)
        assert got["monotone"] is True
        assert got["sensitivity"] > 0.9
        assert got["sign_stable_across_fractions"] is True


def test_the_two_aperture_measurements_are_different_spans(swept):
    """The bound's floor reads the authored parameter; `observe` reads
    the rim. If they ever agreed, `anatomy_floor_audit` would be
    reporting a difference that no longer exists and should be dropped.
    """
    audit = os_.anatomy_floor_audit(swept)
    assert audit["authored_mm_at_rest"] != audit["built_mm_at_rest"]
    assert 0.0 < audit["built_over_authored_at_rest"] < 1.0
    # the finding is that green fractions exist whose BUILT span is
    # under the floor, f=0.000 among them
    assert 0.0 in audit["fractions_green_but_built_below_floor"]
    assert audit["this_lane_changed"].startswith("nothing")


def test_no_other_region_moves(swept):
    """Both orbital knobs are axis-isolated. A knob that reached
    another region while claiming the eyes is the Wave E defect."""
    for knob in os_.KNOBS:
        effect = os_.cross_region_effect(swept, knob, -0.1)
        assert effect["geometry_hash_changed"] is True
        assert effect["moved_outside_the_eyes"] == [], knob
        assert effect["targets_compared"] > 10, \
            "the observed spec was read at the wrong nesting level"


def test_the_width_knob_does_not_reach_the_brow_itself(swept):
    """It moves `brow_to_eye_over_eye_width_*` hard — but through the
    DENOMINATOR, which is the eye it is widening. Recording that as
    brow motion would be the Wave E defect in a third family."""
    spans = os_.span_response(swept, "eye_aperture_width",
                              "brow_to_eye_over_eye_width_r",
                              "sheet_front")
    assert abs(spans["numerator"]["sensitivity"]) < 0.1
    assert abs(spans["denominator"]["sensitivity"]) > 0.9
