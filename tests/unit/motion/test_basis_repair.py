"""Z5 — the base mesh against the Basis, proved off Blender.

Everything here runs without `bpy`. What is established before a single
vertex is written is the arithmetic of the repair and, more importantly,
the arithmetic of every gate that judges it: what each one counts, what
it refuses, and which of them can be made to say the wrong thing by a
rounded number.

THE TWO NUMBERS THIS SUITE IS ABOUT.

    13.388387 mm    how far the shipped subject's base mesh had drifted
                    from the Basis that renders. 3,059 vertices over
                    0.01 mm, worst at vertex 17970, in the shoulder cap.

    0.038893 deg    what `to_mesh()` reports as a normal difference when
                    ONE UNMODIFIED MESH IS EVALUATED TWICE. It is the
                    instrument's own floor and it is not a change. The
                    first version of `normal_agreement_gate` demanded
                    exactly zero degrees and FAILED on it, which is why
                    `test_the_evaluated_normal_bound_is_the_control_and
                    _not_a_number` exists: the bound must come from a
                    control, and a gate handed no control must say
                    UNMEASURED rather than PASS.

Several tests below drive a value of exactly 1e-9 mm through a gate
whose limit is zero, because a limit of zero tested against a figure
rounded to six decimals passes at 1e-9 and that is a tolerance nobody
chose and nobody could see.
"""
from __future__ import annotations

import pytest

from blender_scripts.authoring.motion import basis_repair as br
from blender_scripts.authoring.motion import region_contract as rc


#: The shipped subject's own drift, quoted from Z4's probe
#: `basis_gap.json` so the fixtures are the real defect rather than a
#: convenient one.
WORST_BASE_MM = (300.0995, 104.0176, 1306.3442)
WORST_BASIS_MM = (298.5985, 96.9905, 1295.0474)

#: The measured floor of `_evaluated`'s normals, from `--job control`:
#: one unmodified mesh, evaluated twice, nothing in between.
CONTROL_ANGLE_DEG = 0.038893372426063666


def flat(n, value=(0.0, 0.0, 0.0)):
    return [tuple(value) for _ in range(n)]


# ---------------------------------------------------------------------
# The forbidden operations, refused by name rather than by prose.
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(br.FORBIDDEN_OPERATIONS))
def test_every_forbidden_operation_is_refused_by_name(name):
    with pytest.raises(br.BasisRepairError) as excinfo:
        br.refuse_forbidden_operation(name)
    assert name in str(excinfo.value)


def test_moving_the_basis_is_refused_because_that_is_the_whole_ruling():
    with pytest.raises(br.BasisRepairError) as excinfo:
        br.refuse_forbidden_operation("move_basis")
    assert "canonical" in str(excinfo.value)


def test_an_unnamed_operation_cannot_be_refused_silently():
    """A refusal that is not in the table is not reviewable."""
    with pytest.raises(br.BasisRepairError) as excinfo:
        br.refuse_forbidden_operation("something_nobody_declared")
    assert "FORBIDDEN_OPERATIONS" in str(excinfo.value)


# ---------------------------------------------------------------------
# The thresholds are inherited, and the test says where from.
# ---------------------------------------------------------------------


def test_the_divergence_threshold_is_the_contracts_own():
    assert br.DIVERGENCE_EPS_MM == rc.IMMUTABLE_MAX_DISPLACEMENT_MM


def test_the_normal_criterion_is_verify_freezes_own():
    """`verify_freeze` calls a normal turned at `dot < 1.0 - 1e-6`."""
    assert br.NORMAL_DOT_EPS == 1e-6


def test_the_key_inventory_is_sixty_two_blocks_and_sixty_one_deltas():
    assert br.EXPECTED_KEY_BLOCKS == 62
    assert br.EXPECTED_KEY_DELTAS == 61


def test_the_render_limit_is_zero_and_is_not_a_tolerance():
    assert br.RENDER_DISPLACEMENT_LIMIT_MM == 0.0


# ---------------------------------------------------------------------
# divergence -- a count, a maximum AND an identity.
# ---------------------------------------------------------------------


def test_divergence_reproduces_the_subjects_worst_vertex():
    """THE FIXTURE IS THE PROBE'S DISPLAY COORDINATES, WHICH ARE ROUNDED.

    `basis_gap.json` prints the worst vertex's coordinates to four
    decimal places and its maximum to six. Those are not the same
    precision, so reconstructing the distance from the printed
    coordinates gives 13.388459 where the file, working from the
    unrounded coordinates, recorded 13.388387. The 7.2e-05 mm between
    them is the printing, not a disagreement -- and asserting the
    recorded figure here would have been asserting a number these
    inputs cannot produce.
    """
    report = br.divergence([WORST_BASE_MM], [WORST_BASIS_MM])
    assert report["vertices_over_threshold"] == 1
    assert report["max_vertex"] == 0
    assert round(report["max_mm"], 6) == 13.388459
    assert abs(report["max_mm"] - 13.388387) < 1e-3


def test_divergence_reports_the_identity_and_not_only_a_count():
    report = br.divergence([WORST_BASE_MM], [WORST_BASIS_MM])
    assert report["a_mm"] == [round(c, 4) for c in WORST_BASE_MM]
    assert report["b_mm"] == [round(c, 4) for c in WORST_BASIS_MM]


def test_divergence_counts_exact_equality_separately_from_closeness():
    """After the repair the claim is 'the same number', not 'close'."""
    a = [(1.0, 2.0, 3.0), (1.0, 2.0, 3.0)]
    b = [(1.0, 2.0, 3.0), (1.0, 2.0, 3.0 + 1e-12)]
    report = br.divergence(a, b)
    assert report["exactly_equal"] == 1
    assert report["vertices_over_threshold"] == 0


def test_divergence_refuses_a_comparison_that_does_not_line_up():
    with pytest.raises(br.BasisRepairError) as excinfo:
        br.divergence([(0.0, 0.0, 0.0)], [])
    assert "index for index" in str(excinfo.value)


def test_divergence_carries_an_unrounded_maximum():
    report = br.divergence([(0.0, 0.0, 0.0)], [(0.0, 0.0, 1e-9)])
    assert report["max_mm"] == 0.0
    assert report["max_mm_unrounded"] > 0.0


# ---------------------------------------------------------------------
# render_gate -- zero, absolute, and tested against the RAW number.
# ---------------------------------------------------------------------


def test_render_gate_passes_only_on_a_shape_that_did_not_move():
    report = br.divergence(flat(4), flat(4), eps_mm=0.0)
    gate = br.render_gate(report)
    assert gate["verdict"] == "PASS"
    assert gate["bitwise_identical"] is True
    assert gate["max_displacement_mm"] == 0.0


def test_render_gate_fails_on_a_nanometre_that_rounds_away():
    """THE ROUNDING LEAK. `max_mm` is rounded to six decimals, so a
    displacement of 1e-9 mm reads as 0.0 and a limit of zero tested
    against it would pass. That is a tolerance nobody chose."""
    report = br.divergence([(0.0, 0.0, 0.0)], [(0.0, 0.0, 1e-9)],
                           eps_mm=0.0)
    assert report["max_mm"] == 0.0
    gate = br.render_gate(report)
    assert gate["verdict"] == "FAIL"


def test_render_gate_refuses_a_report_with_no_unrounded_maximum():
    with pytest.raises(br.BasisRepairError) as excinfo:
        br.render_gate({"max_mm": 0.0, "points": 1, "exactly_equal": 1})
    assert "unrounded" in str(excinfo.value)


def test_render_gate_fails_on_the_subjects_own_drift():
    """The negative control: the drift itself must not pass."""
    report = br.divergence([WORST_BASE_MM], [WORST_BASIS_MM], eps_mm=0.0)
    assert br.render_gate(report)["verdict"] == "FAIL"


# ---------------------------------------------------------------------
# landing_gate -- the stricter bound that replaces `positions`.
# ---------------------------------------------------------------------


def test_landing_gate_passes_only_on_bitwise_identity():
    target = [WORST_BASIS_MM, (1.0, 2.0, 3.0)]
    gate = br.landing_gate(list(target), target)
    assert gate["verdict"] == "PASS"
    assert gate["not_exactly_on_target"] == 0


def test_landing_gate_fails_on_a_vertex_that_landed_nearly_right():
    """STRICTER THAN THE CHECK IT REPLACES. `verify_freeze` asks whether
    a vertex moved further than its region allows; this asks whether it
    landed on the one coordinate the ruling names."""
    target = [(1.0, 2.0, 3.0)]
    landed = [(1.0, 2.0, 3.0 + 1e-12)]
    gate = br.landing_gate(landed, target)
    assert gate["verdict"] == "FAIL"
    assert gate["not_exactly_on_target"] == 1
    assert gate["misses"][0]["vertex"] == 0


def test_landing_gate_names_the_check_it_replaces():
    gate = br.landing_gate(flat(1), flat(1))
    assert gate["replaces_declared_check"] == "positions"


def test_landing_gate_refuses_two_meshes_that_are_not_the_same_mesh():
    with pytest.raises(br.BasisRepairError) as excinfo:
        br.landing_gate(flat(2), flat(3))
    assert "same mesh" in str(excinfo.value)


# ---------------------------------------------------------------------
# normal_agreement_gate -- the bound is a MEASUREMENT, not a number.
# ---------------------------------------------------------------------


def test_the_evaluated_normal_bound_is_the_control_and_not_a_number():
    """The subject's own figures. 3,346 base normals disagreed with the
    rendered ones before and none do after; the 0.038893 deg of
    evaluated movement is exactly what an UNMODIFIED mesh reports
    through the same instrument, so it is the floor and not a change."""
    gate = br.normal_agreement_gate(3346, 0, 0, CONTROL_ANGLE_DEG,
                                    CONTROL_ANGLE_DEG)
    assert gate["verdict"] == "PASS"
    assert gate["within_the_control_floor"] is True


def test_a_missing_control_is_unmeasured_and_never_a_pass():
    """`Gate.evaluate` returns UNMEASURED for a missing key rather than
    FAIL, and a check wired to nothing looks live forever while never
    running. Not under this roof."""
    gate = br.normal_agreement_gate(3346, 0, 0, 0.0, None)
    assert gate["verdict"] == "UNMEASURED"


def test_a_normal_change_above_the_control_floor_still_fails():
    """The bound was not widened to admit any result: exceed the floor
    and the gate is red again."""
    gate = br.normal_agreement_gate(3346, 0, 0,
                                    CONTROL_ANGLE_DEG * 2.0,
                                    CONTROL_ANGLE_DEG)
    assert gate["verdict"] == "FAIL"


def test_a_turned_normal_fails_whatever_the_angle_says():
    """Zero turned by `verify_freeze`'s own criterion is a separate
    clause and it is inherited, not invented."""
    gate = br.normal_agreement_gate(3346, 0, 1, 0.0, CONTROL_ANGLE_DEG)
    assert gate["verdict"] == "FAIL"


def test_base_normals_still_disagreeing_after_the_repair_fails():
    gate = br.normal_agreement_gate(3346, 12, 0, 0.0, CONTROL_ANGLE_DEG)
    assert gate["verdict"] == "FAIL"


# ---------------------------------------------------------------------
# key_inventory_gate -- 62 blocks, relative, every value still zero.
# ---------------------------------------------------------------------


def inventory(blocks=None, use_relative=True, basis="Basis"):
    if blocks is None:
        blocks = [{"name": basis, "value": 0.0, "relative_key": basis}]
        blocks += [{"name": f"k{i}", "value": 0.0, "relative_key": basis}
                   for i in range(br.EXPECTED_KEY_BLOCKS - 1)]
    return {"blocks": blocks, "use_relative": use_relative,
            "basis_name": basis}


def test_key_inventory_gate_passes_on_the_subjects_own_state():
    gate = br.key_inventory_gate(inventory())
    assert gate["verdict"] == "PASS"
    assert gate["blocks"] == 62
    assert gate["deltas"] == 61


def test_a_dropped_key_fails():
    blocks = inventory()["blocks"][:-1]
    assert br.key_inventory_gate(inventory(blocks))["verdict"] == "FAIL"


def test_absolute_keys_fail_because_the_basis_stops_being_what_renders():
    gate = br.key_inventory_gate(inventory(use_relative=False))
    assert gate["verdict"] == "FAIL"
    problems = [p["problem"] for p in gate["problems"]]
    assert "use_relative" in problems


def test_a_key_driven_off_zero_fails():
    inv = inventory()
    inv["blocks"][7]["value"] = 0.25
    gate = br.key_inventory_gate(inv)
    assert gate["verdict"] == "FAIL"
    assert gate["nonzero_values"][0]["name"] == "k6"


def test_a_key_rebased_onto_something_other_than_the_basis_fails():
    """A re-based delta is a face that moves wrong only when an
    expression fires, which no still render would ever show."""
    inv = inventory()
    inv["blocks"][7]["relative_key"] = "k1"
    gate = br.key_inventory_gate(inv)
    assert gate["verdict"] == "FAIL"
    problems = [p["problem"] for p in gate["problems"]]
    assert "relative_key_is_not_basis" in problems


# ---------------------------------------------------------------------
# delta_digest / delta_gate -- the DELTAS, not the key count.
# ---------------------------------------------------------------------


def test_a_digest_survives_noise_below_the_rounding():
    a = [(0.001, 0.002, 0.003)]
    b = [(0.001 + 1e-9, 0.002, 0.003)]
    assert br.delta_digest(a) == br.delta_digest(b)


def test_a_digest_moves_on_a_change_at_the_rounding():
    a = [(0.001, 0.002, 0.003)]
    b = [(0.001 + 1e-4, 0.002, 0.003)]
    assert br.delta_digest(a) != br.delta_digest(b)


def test_negative_zero_and_zero_digest_the_same():
    """Without this a delta component that is float noise on the
    negative side hashes differently from the identical noise on the
    positive side, and the digest reports a change that does not
    exist."""
    assert br.delta_digest([(-1e-12, 0.0, 0.0)]) == br.delta_digest(
        [(0.0, 0.0, 0.0)])


def test_an_all_zero_delta_digests_as_an_empty_one():
    assert br.delta_digest([(0.0, 0.0, 0.0)] * 5) == br.delta_digest([])


def test_delta_gate_passes_when_every_delta_is_unchanged():
    before = {"__BASIS__": "a"}
    before.update({f"k{i}": f"d{i}" for i in range(61)})
    gate = br.delta_gate(before, dict(before))
    assert gate["verdict"] == "PASS"
    assert gate["deltas_compared"] == 61
    assert gate["basis_carried_absolute"] is True


def test_delta_gate_fails_when_one_delta_of_sixty_one_moved():
    before = {"__BASIS__": "a"}
    before.update({f"k{i}": f"d{i}" for i in range(61)})
    after = dict(before)
    after["k42"] = "moved"
    gate = br.delta_gate(before, after)
    assert gate["verdict"] == "FAIL"
    assert gate["changed"][0]["key"] == "k42"


def test_delta_gate_fails_when_the_basis_itself_was_rewritten():
    """A rewritten Basis re-bases all 61 other keys at once and would
    cancel out of every one of their deltas. It is carried as ABSOLUTE
    coordinates so it cannot."""
    before = {"__BASIS__": "a"}
    before.update({f"k{i}": f"d{i}" for i in range(61)})
    after = dict(before)
    after["__BASIS__"] = "rewritten"
    assert br.delta_gate(before, after)["verdict"] == "FAIL"


def test_delta_gate_fails_when_the_right_count_holds_the_wrong_names():
    before = {"__BASIS__": "a"}
    before.update({f"k{i}": f"d{i}" for i in range(61)})
    after = {"__BASIS__": "a"}
    after.update({f"j{i}": f"d{i}" for i in range(61)})
    gate = br.delta_gate(before, after)
    assert gate["verdict"] == "FAIL"


# ---------------------------------------------------------------------
# full_identities -- a ceiling is not a measurement.
# ---------------------------------------------------------------------


def test_the_identity_limit_is_the_subjects_own_vertex_count():
    """`verify_freeze`'s normals loop BREAKS at `max_identities`, so a
    count equal to the limit is a ceiling. Z4 read 64 at the default and
    82 when it asked for 4096: the same subject, the same check, and one
    of those numbers was a page size."""
    assert br.full_identities(28353) == 28353


def test_a_zero_vertex_subject_is_a_loading_failure_and_not_a_result():
    with pytest.raises(br.BasisRepairError):
        br.full_identities(0)


# ---------------------------------------------------------------------
# freeze_with_declared_edits -- named, never suppressed.
# ---------------------------------------------------------------------


def freeze(**overrides):
    checks = {name: {"pass": True} for name in br.ALL_FREEZE_CHECKS}
    checks.update({k: {"pass": v} for k, v in overrides.items()})
    return {"verdict": "PASS", "checks": checks}


def test_a_clean_freeze_reads_as_a_declared_edit():
    reading = br.freeze_with_declared_edits(freeze())
    assert reading["verdict"] == "DECLARED_EDIT"
    assert reading["other_checks_clean"] is True


def test_the_declared_checks_are_the_two_this_edit_lands_on():
    assert br.DECLARED_EDIT_CHECKS == ("positions", "normals")


def test_a_declared_check_that_did_fail_is_still_a_declared_edit():
    reading = br.freeze_with_declared_edits(
        freeze(positions=False, normals=False))
    assert reading["verdict"] == "DECLARED_EDIT"
    assert reading["declared_edits_present"] == {"positions": True,
                                                 "normals": True}


@pytest.mark.parametrize("check", ["topology", "uvs", "materials",
                                   "vertex_groups", "shape_keys"])
def test_any_other_dirty_check_is_a_fail(check):
    """Declaring two checks does not quiet the other five."""
    reading = br.freeze_with_declared_edits(freeze(**{check: False}))
    assert reading["verdict"] == "FAIL"
    assert check in reading["unclean_checks"]


def test_a_check_that_never_ran_is_a_fail_and_not_a_pass():
    """An unmeasured check is not a clean one."""
    raw = freeze()
    del raw["checks"]["vertex_groups"]
    reading = br.freeze_with_declared_edits(raw)
    assert reading["verdict"] == "FAIL"
    assert "vertex_groups" in reading["missing_checks"]


def test_a_declared_check_that_never_ran_is_a_fail_too():
    """Declaring a check that did not run would be the quietest possible
    way to hide that it did not run."""
    raw = freeze()
    del raw["checks"]["normals"]
    reading = br.freeze_with_declared_edits(raw)
    assert reading["verdict"] == "FAIL"
    assert "normals" in reading["missing_declared_checks"]


def test_declaring_nothing_is_refused():
    with pytest.raises(br.BasisRepairError):
        br.freeze_with_declared_edits(freeze(), declared=())


def test_declaring_a_check_that_does_not_exist_is_refused():
    with pytest.raises(br.BasisRepairError) as excinfo:
        br.freeze_with_declared_edits(freeze(), declared=("psoitions",))
    assert "suppresses nothing" in str(excinfo.value)


def test_weight_explainability_is_never_a_must_be_clean_check():
    """It reported 0 unexplained on the comparison where 85 immutable
    vertices moved. Signal only, never a verdict."""
    assert "weight_explainability" not in br.ALL_FREEZE_CHECKS


# ---------------------------------------------------------------------
# attribution_verdict -- "most of them" is not an attribution.
# ---------------------------------------------------------------------


def test_the_subjects_own_attribution_is_complete():
    """3,059 drifted vertices, 3,059 matching c16's own selection rule,
    and 13.3883 against 13.388387."""
    verdict = br.attribution_verdict(3059, 3059, 3094, 13.3883, 13.388387)
    assert verdict["verdict"] == "ATTRIBUTED"
    assert verdict["magnitudes_agree"] is True


def test_one_unexplained_vertex_downgrades_the_attribution():
    """If some drifted vertices fall outside c16's rule then something
    else moved them too, and naming c16 would close the question with a
    second cause still open."""
    verdict = br.attribution_verdict(3059, 3058, 3094, 13.3883, 13.388387)
    assert verdict["verdict"] == "PARTIAL"


def test_matching_vertices_with_the_wrong_magnitude_is_not_attributed():
    verdict = br.attribution_verdict(3059, 3059, 3094, 2.0, 13.388387)
    assert verdict["verdict"] == "PARTIAL"


def test_nothing_matching_is_not_attributed():
    verdict = br.attribution_verdict(3059, 0, 3094, 13.3883, 13.388387)
    assert verdict["verdict"] == "NOT_ATTRIBUTED"


def test_no_drift_attributes_nothing_rather_than_passing():
    verdict = br.attribution_verdict(0, 0, 3094, 13.3883, 0.0)
    assert verdict["verdict"] == "NOTHING_TO_ATTRIBUTE"


def test_a_missing_c16_record_cannot_manufacture_an_attribution():
    verdict = br.attribution_verdict(3059, 3059, None, None, 13.388387)
    assert verdict["verdict"] != "ATTRIBUTED"


# ---------------------------------------------------------------------
# repair_verdict -- it fails closed.
# ---------------------------------------------------------------------


def test_the_composite_passes_only_when_every_gate_did():
    gates = {"a": {"verdict": "PASS"}, "b": {"verdict": "DECLARED_EDIT"}}
    assert br.repair_verdict(gates)["verdict"] == "PASS"


def test_one_red_gate_fails_the_composite():
    gates = {"a": {"verdict": "PASS"}, "b": {"verdict": "FAIL"}}
    assert br.repair_verdict(gates)["verdict"] == "FAIL"


def test_an_unmeasured_gate_is_not_a_pass():
    gates = {"a": {"verdict": "PASS"}, "b": {"verdict": "UNMEASURED"}}
    assert br.repair_verdict(gates)["verdict"] == "FAIL"


def test_a_gate_that_is_absent_entirely_is_not_a_pass():
    gates = {"a": {"verdict": "PASS"}, "b": None}
    assert br.repair_verdict(gates)["verdict"] == "FAIL"


def test_no_gates_at_all_is_not_a_pass():
    assert br.repair_verdict({})["verdict"] == "FAIL"


# ---------------------------------------------------------------------
# The direction of the ruling, stated as a test.
# ---------------------------------------------------------------------


def test_the_repair_moves_the_base_mesh_and_never_the_basis():
    """The one sentence this lane cannot get wrong. The Basis is what
    renders, exports and ships, so it is the shape Gary approved; moving
    it to meet the base mesh would silently alter an approved avatar by
    up to 13.4 mm."""
    source = br.__doc__ or ""
    assert "The Basis is canonical" in source
    with pytest.raises(br.BasisRepairError):
        br.refuse_forbidden_operation("move_basis")
