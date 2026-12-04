"""Four instruments that reported more than they measured.

Every test here is a NEGATIVE FIXTURE: a record that WOULD have been
misread, asserted to no longer be misreadable. A positive test passes
just as happily against a reader that believes everything it sees, so
the fixtures below are the documents these four producers actually used
to emit.

HOW THE GUARDS ARE LOADED, and why it is not an import.

All four producers import `bpy` at module scope, and so do the
`common.py` helpers they import (`lb_retopo/common.py`,
`lb_rig/common.py`, `lb_unity/common.py`, `boards.py`, `rigboards.py`)
-- none of which this lane owns. So none of the four can be imported on
a host. The obvious workaround is to inject a fake `bpy` into
`sys.modules` and import anyway; that would prove nothing about Blender
and would quietly make every Blender-dependent line "covered".

Instead the guards are COMPILED FROM THE REAL SOURCE FILE. `load_pure`
parses the producer, keeps only the named top-level constants and
functions, and executes those in a namespace holding only what a pure
function is allowed to touch. If a guard is renamed, moved or made to
depend on `bpy`, the load fails loudly rather than skipping. What this
does NOT prove is anything about the Blender half of these modules, and
it does not pretend to.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]

S3 = REPO_ROOT / "blender_scripts/authoring/lb_retopo/s3_limbs.py"
S9 = REPO_ROOT / "blender_scripts/authoring/lb_retopo/s9_board.py"
G3 = REPO_ROOT / "blender_scripts/authoring/lb_rig/g3_poses.py"
U0 = REPO_ROOT / "blender_scripts/authoring/lb_unity/u0_export.py"


def _top_level_name(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target = node.targets[0]
        if isinstance(target, ast.Name):
            return target.id
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return node.target.id
    return None


def load_pure(path: Path, names, extra=None):
    """Execute ONLY the named top-level definitions from a producer.

    Raises rather than skipping when a name is missing: a guard that
    disappeared must fail this suite, not quietly stop being tested.
    """
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    wanted = list(names)
    keep, found = [], []
    for node in tree.body:
        name = _top_level_name(node)
        if name in wanted:
            keep.append(node)
            found.append(name)
    missing = sorted(set(wanted) - set(found))
    assert not missing, (
        f"{path.name} no longer defines {missing} at module level; the "
        f"guard was renamed or moved and is no longer under test")
    namespace = {"__name__": f"pure_{path.stem}", "json": json,
                 "hashlib": hashlib}
    namespace.update(extra or {})
    module = ast.Module(body=keep, type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)  # noqa: S102
    return namespace


def calls_in(path: Path, function_name: str) -> set:
    """Every function name called inside one top-level function."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == function_name:
            out = set()
            for inner in ast.walk(node):
                if isinstance(inner, ast.Call):
                    func = inner.func
                    if isinstance(func, ast.Name):
                        out.add(func.id)
                    elif isinstance(func, ast.Attribute):
                        out.add(func.attr)
            return out
    raise AssertionError(f"{path.name} has no top-level {function_name}()")


def source_of(path: Path, function_name: str) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    lines = path.read_text(encoding="utf-8").splitlines()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == function_name:
            return "\n".join(lines[node.lineno - 1:node.end_lineno])
    raise AssertionError(f"{path.name} has no top-level {function_name}()")


# =====================================================================
# (a) S3 -- the rings are crossing-edge counts
# =====================================================================


@pytest.fixture(scope="module")
def s3():
    return load_pure(S3, ["QUANTITY_METHODS", "UNMEASURED_QUANTITIES",
                          "joint_quantity", "audit_joint_row"])


def _wrist_row(s3, **overrides):
    """The wrist row as this stage really produces it: 74 crossing
    edges and 13 ESTIMATED loops -- the numbers behind the quoted
    "74/66 rings"."""
    row = {
        "ring_resolution": 74,
        "loops_in_zone": 13,
        "ring_ok": True,
        "loops_ok": True,
        "measurement_method": s3["QUANTITY_METHODS"],
    }
    row.update(overrides)
    return row


def test_a_row_cannot_be_asked_for_a_traversed_loop_count(s3):
    """THE misreading. `ring_resolution` was quoted as a traversed ring
    count for the wrist; it counts edges crossing a plane."""
    row = _wrist_row(s3)
    with pytest.raises(ValueError) as exc:
        s3["joint_quantity"](row, "traversed_loops")
    assert "does not measure" in str(exc.value)
    assert "crossing edges" in str(exc.value)


def test_the_quads_around_the_limb_reading_is_refused(s3):
    """The module docstring's own phrase. It is true only if every
    crossing edge lies on one closed ring, which is never checked."""
    with pytest.raises(ValueError):
        s3["joint_quantity"](_wrist_row(s3), "quads_around_the_limb")


def test_a_row_cannot_be_asked_whether_the_joint_bends(s3):
    """This stage never poses anything."""
    for quantity in ("bend_quality", "deformation_pass"):
        with pytest.raises(ValueError):
            s3["joint_quantity"](_wrist_row(s3), quantity)


def test_the_two_quantities_it_does_measure_still_read(s3):
    row = _wrist_row(s3)
    assert s3["joint_quantity"](row, "ring_resolution") == 74
    assert s3["joint_quantity"](row, "loops_in_zone") == 13


def test_a_row_claiming_traversed_loops_fails_the_audit(s3):
    """NEGATIVE FIXTURE: the report a reader would have believed."""
    lying = dict(s3["QUANTITY_METHODS"])
    lying["ring_resolution"] = dict(lying["ring_resolution"])
    lying["ring_resolution"]["traverses_a_closed_ring"] = True
    lying["ring_resolution"]["is_a_loop_count"] = True
    problems = s3["audit_joint_row"](
        _wrist_row(s3, measurement_method=lying))
    assert problems
    assert any("traverses_a_closed_ring=True" in p for p in problems)
    assert any("is_a_loop_count=True" in p for p in problems)


def test_a_row_that_hides_the_estimate_fails_the_audit(s3):
    """`loops_in_zone` is a span divided by a median edge length.
    Annotating it as measured is the same overstatement."""
    lying = dict(s3["QUANTITY_METHODS"])
    lying["loops_in_zone"] = dict(lying["loops_in_zone"])
    lying["loops_in_zone"]["estimated"] = False
    problems = s3["audit_joint_row"](
        _wrist_row(s3, measurement_method=lying))
    assert any("estimated" in p for p in problems)


def test_a_row_with_no_method_beside_the_number_fails(s3):
    """The row as it used to be written."""
    row = {"ring_resolution": 74, "loops_in_zone": 13}
    problems = s3["audit_joint_row"](row)
    assert problems == ["the row carries no measurement_method, so its "
                        "numbers travel without saying what they are"]


def test_a_row_that_reports_an_unmeasurable_quantity_fails(s3):
    problems = s3["audit_joint_row"](_wrist_row(s3, traversed_loops=74))
    assert any("traversed_loops" in p for p in problems)


def test_an_honest_row_passes_the_audit(s3):
    assert s3["audit_joint_row"](_wrist_row(s3)) == []


def test_neither_quantity_claims_to_traverse_or_to_bend(s3):
    for quantity, method in s3["QUANTITY_METHODS"].items():
        assert method["traverses_a_closed_ring"] is False, quantity
        assert method["is_a_loop_count"] is False, quantity
        assert method["tests_bending"] is False, quantity
    assert s3["QUANTITY_METHODS"]["loops_in_zone"]["estimated"] is True
    assert s3["QUANTITY_METHODS"]["ring_resolution"]["estimated"] is False


def test_the_method_is_carried_in_the_row_the_stage_writes():
    """WIRED, not a helper beside the producer: `measure_joint` is what
    builds a joint row, and the annotation has to be in what it
    returns."""
    body = source_of(S3, "measure_joint")
    assert '"measurement_method": QUANTITY_METHODS' in body


def test_the_threshold_block_says_which_quantity_it_gates():
    body = source_of(S3, "main")
    assert "threshold_meanings" in body
    assert "gates_the_quantity" in body


def test_the_old_threshold_keys_are_still_plain_integers():
    """Historical JSON must stay readable: `thresholds` keeps its two
    integer-valued keys and the annotation is added BESIDE it."""
    body = source_of(S3, "main")
    assert '"thresholds": {"ring_resolution": MIN_RING_RESOLUTION,' in body
    assert '"loops_in_zone": MIN_LOOPS_IN_ZONE}' in body


def test_s3_no_longer_announces_a_literal_ok():
    """The same defect as g3_poses, in the same wave's owned file."""
    body = source_of(S3, "main")
    assert '"stage": "s3_limbs", "ok": True' not in body
    assert '"ok": not report["failing_after"]' in body


# =====================================================================
# (b) g3_poses -- ok:true announced beside its own failures
# =====================================================================


@pytest.fixture(scope="module")
def g3():
    return load_pure(G3, ["OK_CLAIM_SCOPE", "announced_ok",
                          "pose_announcement", "audit_announcement"])


#: The five clipping failures of the original run, verbatim in shape.
FIVE_FAILURES = [
    {"pose": "shoulder_raise", "clipping_above_rest_pct": 1.9},
    {"pose": "elbow_bend", "clipping_above_rest_pct": 2.4},
    {"pose": "hip_flex", "clipping_above_rest_pct": 1.3},
    {"pose": "knee_bend", "clipping_above_rest_pct": 3.1},
    {"pose": "neck_turn", "clipping_above_rest_pct": 1.2},
]


def test_ok_true_beside_five_failures_fails_the_audit(g3):
    """NEGATIVE FIXTURE: the exact document the original run emitted --
    exit 0, ok True, and five clipping failures in the same dict."""
    problems = g3["audit_announcement"]({
        "stage": "g3_poses", "ok": True, "sheet": "deformation_sheet.png",
        "poses": 15, "failures": FIVE_FAILURES})
    assert problems
    assert any("ok is announced True beside 5 reported failure(s)" in p
               for p in problems)


def test_ok_cannot_be_computed_true_while_failures_is_non_empty(g3):
    assert g3["announced_ok"](FIVE_FAILURES) is False
    assert g3["pose_announcement"]("s.png", 15, FIVE_FAILURES)["ok"] is False


def test_ok_is_true_only_when_nothing_failed(g3):
    payload = g3["pose_announcement"]("s.png", 15, [])
    assert payload["ok"] is True
    assert g3["audit_announcement"](payload) == []


def test_the_producer_payload_never_fails_its_own_audit(g3):
    """Whatever the failures are, what the stage announces is
    self-consistent."""
    for failures in ([], FIVE_FAILURES[:1], FIVE_FAILURES):
        payload = g3["pose_announcement"]("s.png", 15, failures)
        assert g3["audit_announcement"](payload) == [], failures


def test_the_announcement_says_ok_is_not_a_qa_verdict(g3):
    payload = g3["pose_announcement"]("s.png", 15, [])
    assert payload["not_a_qa_verdict"] is True
    assert payload["not_a_visual_approval"] is True
    assert payload["ok_is_derived_from"] == "failures"
    assert "exit code" in payload["not_the_process_exit_code"]


def test_an_announcement_that_drops_that_disclaimer_fails(g3):
    """A payload may not go back to asserting `ok` bare."""
    payload = g3["pose_announcement"]("s.png", 15, [])
    del payload["not_a_qa_verdict"]
    assert any("not a QA verdict" in p
               for p in g3["audit_announcement"](payload))


def test_a_failure_count_that_disagrees_with_the_list_fails(g3):
    payload = g3["pose_announcement"]("s.png", 15, FIVE_FAILURES)
    payload["failure_count"] = 0
    assert any("failure_count says 0" in p
               for p in g3["audit_announcement"](payload))


def test_ok_false_with_nothing_named_as_failing_fails(g3):
    """The opposite overstatement: refusing without saying why."""
    assert any("does not say what failed" in p for p in
               g3["audit_announcement"]({"ok": False, "failures": []}))


def test_g3_announces_through_the_derived_builder():
    """WIRED: `main` must not hand-build the payload again."""
    body = source_of(G3, "main")
    assert "pose_announcement(sheet, len(results), failures)" in body
    assert '"ok": True' not in body


def test_the_durable_report_carries_the_same_derivation():
    """A reader of g3_poses.json never sees the stdout payload."""
    body = source_of(G3, "main")
    assert 'report["ok"] = announced_ok(failures)' in body
    assert 'report["ok_claim_scope"] = OK_CLAIM_SCOPE' in body


# =====================================================================
# (c) S9 -- clay on the candidate only
# =====================================================================


@pytest.fixture(scope="module")
def s9():
    return load_pure(S9, ["TREATMENTS", "treatment_record",
                          "audit_board_record"])


def test_clay_on_the_candidate_only_is_not_a_matched_comparison(s9):
    """The default board: textured master beside clay candidate."""
    record = s9["treatment_record"](master_clay=False, candidate_clay=True)
    assert record["master"] == "textured"
    assert record["candidate"] == "clay"
    assert record["comparison_matched"] is False
    assert "difference of treatment, not of form" in record["why_not_matched"]


def test_a_record_claiming_a_matched_comparison_with_one_sided_clay_fails(s9):
    """NEGATIVE FIXTURE: a board labelled a clay comparison that is
    two rendering treatments of two different subjects."""
    problems = s9["audit_board_record"]({
        "stage": "s9_board", "label": "R1",
        "treatments": {"master": "textured", "candidate": "clay",
                       "comparison_matched": True}})
    assert problems
    assert any("claims comparison_matched=True" in p for p in problems)


def test_the_opt_in_that_covers_both_subjects_is_matched(s9):
    record = s9["treatment_record"](master_clay=True, candidate_clay=True)
    assert record["comparison_matched"] is True
    assert record["master"] == record["candidate"] == "clay"
    assert "why_not_matched" not in record
    assert s9["audit_board_record"]({"treatments": record}) == []


def test_textured_on_both_sides_is_also_matched(s9):
    record = s9["treatment_record"](master_clay=False, candidate_clay=False)
    assert record["comparison_matched"] is True
    assert s9["audit_board_record"]({"treatments": record}) == []


def test_a_board_record_that_omits_the_treatments_fails(s9):
    """The record as it used to be written: a legend naming two
    subjects and nothing at all about how each was rendered."""
    problems = s9["audit_board_record"]({
        "stage": "s9_board", "label": "R1",
        "legend": {"left_orange_tab": "APPROVED MESHY MASTER 0.1.0",
                   "right_blue_tab": "PC RETOPO 0.2.0 candidate"}})
    assert problems == ["the board record does not say which treatment "
                        "each subject got"]


def test_the_producer_record_never_fails_its_own_audit(s9):
    for master_clay in (True, False):
        for candidate_clay in (True, False):
            record = s9["treatment_record"](master_clay, candidate_clay)
            assert s9["audit_board_record"]({"treatments": record}) == []


def test_s9_writes_the_treatments_into_the_board_record():
    """WIRED: derived in `main` and written to board_<label>.json."""
    body = source_of(S9, "main")
    assert "treatments = treatment_record(" in body
    assert '"treatments": treatments,' in body


def test_the_clay_master_opt_in_defaults_to_off():
    """DEFAULT BEHAVIOUR IS UNCHANGED, so no board that already exists
    would be re-rendered differently. What changed is that the record
    now says the comparison is not matched."""
    body = source_of(S9, "main")
    assert 'clay_master = bool(int(job.get("clay_master", 0)))' in body


# =====================================================================
# (d) u0_export -- the content fingerprint is inventory-only
# =====================================================================


@pytest.fixture(scope="module")
def u0():
    return load_pure(U0, ["FINGERPRINT_SCOPE", "GEOMETRY_QUANTUM_M",
                          "GEOMETRY_SCOPE", "fingerprint", "_quantised",
                          "geometry_digest", "audit_export_report"])


def _inventory():
    """One survey shape, as `survey()` builds it: names and counts, and
    not one coordinate."""
    return {
        "meshes": {"Body": {"vertices": 14550, "triangles": 27314,
                            "materials": ["lb_body"],
                            "uv_layers": ["UVMap"],
                            "vertex_groups": 59,
                            "shape_keys": ["Blink", "vrc.v_aa"]}},
        "mesh_count": 1, "armature": "Armature",
        "bones": ["Hips", "Spine"], "bone_count": 2,
        "total_vertices": 14550, "total_triangles": 27314,
        "materials": ["lb_body"],
    }


def _geometry(u0, shift=0.0):
    quantum = u0["GEOMETRY_QUANTUM_M"]
    return {
        "meshes": {"Body": {
            "points": u0["_quantised"]([0.0, 0.0, 0.0,
                                        1.0 + shift, 0.5, 0.25]),
            "shape_deltas": {"Blink": u0["_quantised"]([0.0, 0.002, 0.0])},
        }},
        "bones": {"Hips": {"head": u0["_quantised"]([0.0, 0.0, 0.9]),
                           "tail": u0["_quantised"]([0.0, 0.0, 1.0]),
                           "matrix_local": u0["_quantised"]([1.0, 0.0, 0.0,
                                                             0.0]),
                           "parent": None}},
        "quantum_m": quantum,
    }


def test_equal_inventory_fingerprints_do_not_mean_equal_geometry(u0):
    """THE ACCEPTANCE CASE. Two exports whose inventories are identical
    and whose coordinates are not: the fingerprints match and the
    geometry digests must not."""
    left, right = _inventory(), _inventory()
    assert u0["fingerprint"](left) == u0["fingerprint"](right)

    moved = _geometry(u0, shift=0.001)          # 1 mm
    assert u0["geometry_digest"](_geometry(u0)) != \
        u0["geometry_digest"](moved)


def test_a_shape_key_delta_alone_moves_the_geometry_digest(u0):
    """The fingerprint sees shape key NAMES only, so a changed delta
    under an unchanged name is invisible to it."""
    base = _geometry(u0)
    changed = _geometry(u0)
    changed["meshes"]["Body"]["shape_deltas"]["Blink"] = \
        u0["_quantised"]([0.0, 0.009, 0.0])
    assert u0["geometry_digest"](base) != u0["geometry_digest"](changed)


def test_a_bone_rest_transform_alone_moves_the_geometry_digest(u0):
    """The fingerprint sees bone NAMES only. A rig whose bones sit
    elsewhere, or are rolled differently, digests the same there."""
    base = _geometry(u0)
    for field, value in (("head", [0.0, 0.0, 0.95]),
                         ("matrix_local", [0.0, 1.0, 0.0, 0.0])):
        changed = _geometry(u0)
        changed["bones"]["Hips"][field] = u0["_quantised"](value)
        assert u0["geometry_digest"](base) != u0["geometry_digest"](changed), \
            field


def test_the_geometry_digest_is_stable_under_float_noise(u0):
    """Quantised to a micron: a digest that reported float32 noise as a
    geometry change would be ignored within a week."""
    noisy = _geometry(u0, shift=1e-9)
    assert u0["geometry_digest"](_geometry(u0)) == \
        u0["geometry_digest"](noisy)


def test_the_two_digests_are_separately_named_and_not_collapsed(u0):
    assert u0["FINGERPRINT_SCOPE"]["name"] == "content_fingerprint"
    assert u0["GEOMETRY_SCOPE"]["name"] == "geometry_digest"
    assert u0["FINGERPRINT_SCOPE"]["name"] != u0["GEOMETRY_SCOPE"]["name"]
    assert u0["FINGERPRINT_SCOPE"]["is_an_inventory_only"] is True
    assert u0["GEOMETRY_SCOPE"]["is_an_inventory_only"] is False


def test_the_fingerprint_scope_names_what_it_cannot_see(u0):
    excludes = u0["FINGERPRINT_SCOPE"]["excludes"]
    for absent in ("vertex positions", "shape key deltas",
                   "bone rest transforms"):
        assert absent in excludes, absent
    assert u0["FINGERPRINT_SCOPE"]["geometry_is_covered_by"] == \
        "geometry_digest"


def test_a_report_with_a_bare_fingerprint_fails_the_audit(u0):
    """NEGATIVE FIXTURE: the report as it used to be written -- a
    `content_fingerprint` with no scope beside it and no digest in the
    document covering a single coordinate."""
    problems = u0["audit_export_report"]({
        "stage": "u0_export",
        "content_fingerprint": "0" * 64,
        "why_a_fingerprint": "an FBX carries a creation timestamp"})
    assert problems
    assert any("no scope beside it" in p for p in problems)
    assert any("nothing in it covers a coordinate" in p for p in problems)


def test_a_report_whose_scope_denies_the_gap_fails(u0):
    scope = dict(u0["FINGERPRINT_SCOPE"])
    scope["is_an_inventory_only"] = False
    problems = u0["audit_export_report"]({
        "content_fingerprint": "0" * 64,
        "content_fingerprint_scope": scope,
        "geometry_digest": "1" * 64,
        "geometry_digest_scope": u0["GEOMETRY_SCOPE"]})
    assert any("inventory only" in p for p in problems)


def test_a_report_that_collapses_the_two_scopes_fails(u0):
    """One number answering both questions hides which one it
    answered."""
    problems = u0["audit_export_report"]({
        "content_fingerprint": "0" * 64,
        "content_fingerprint_scope": u0["FINGERPRINT_SCOPE"],
        "geometry_digest": "1" * 64,
        "geometry_digest_scope": u0["FINGERPRINT_SCOPE"]})
    assert any("same scope name" in p for p in problems)


def test_a_correctly_scoped_report_passes(u0):
    assert u0["audit_export_report"]({
        "content_fingerprint": "0" * 64,
        "content_fingerprint_scope": u0["FINGERPRINT_SCOPE"],
        "geometry_digest": "1" * 64,
        "geometry_digest_scope": u0["GEOMETRY_SCOPE"]}) == []


def test_u0_declares_the_scope_in_the_artifact_and_wires_both_digests():
    """WIRED: the scope has to be in the written report, not only in a
    module constant a reader of the JSON never sees."""
    body = source_of(U0, "main")
    assert 'report["content_fingerprint_scope"] = FINGERPRINT_SCOPE' in body
    assert 'report["geometry_digest"] = geometry_digest(after_geometry)' \
        in body
    assert 'report["geometry_digest_scope"] = GEOMETRY_SCOPE' in body


def test_the_determinism_check_now_compares_geometry_too():
    """`content_identical` would have stayed True across two exports
    whose every coordinate differed."""
    body = source_of(U0, "main")
    assert '"geometry_identical": geometry_digest(second_geometry)' in body
    assert "after_geometry = geometry_survey(" in body


def test_geometry_survey_reads_in_a_name_sorted_order():
    """A digest that depended on the order Blender returned meshes,
    shape keys or bones would differ between two identical scenes."""
    body = source_of(U0, "geometry_survey")
    assert "sorted(objects.items())" in body
    assert "sorted(rig.data.bones, key=lambda b: b.name)" in body
    assert "for k in sorted(deltas)" in body


# =====================================================================
# The producers still parse, and none of them grew a bpy stub
# =====================================================================


@pytest.mark.parametrize("path", [S3, S9, G3, U0],
                         ids=lambda p: p.name)
def test_the_producer_still_parses(path):
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


@pytest.mark.parametrize("path", [S3, S9, G3, U0],
                         ids=lambda p: p.name)
def test_no_producer_grew_a_fake_bpy(path):
    """A stub would make these modules importable and prove nothing."""
    source = path.read_text(encoding="utf-8")
    assert "sys.modules[\"bpy\"]" not in source
    assert "sys.modules['bpy']" not in source
