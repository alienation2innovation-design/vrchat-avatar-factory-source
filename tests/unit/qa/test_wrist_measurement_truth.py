"""Producer-to-gate regressions for the wrist production path.

WRITTEN BEFORE THE FIX and run against 04525dd5 to show each false pass.
Every test drives the REAL gate (`factory.qa.wristgates.evaluate` /
`Gate.evaluate`) or the REAL producer function -- never a predicate
restated inside the test -- because a predicate-only test passes
against a reader that believes everything it sees.

The six classes, each one a way the wrist path reported PASS about
something it never measured:

  1. VISIBLE CONNECTOR FACES -- the producer passed the literal ``0``
     for ``connector_faces_visible_outside_bracer``. Nothing counted.
  2. UNKNOWN MATERIALS -- ``_roles`` gave every unrecognised material
     the role ``body``, so gate 4 could never see an unknown owner.
  3. COLLAPSED UV FACES -- the integration writer that CREATED the
     1,040 zero-area UV faces had no UV gate at all.
  4. MISSING BOUNDS -- the envelope gate began ``pass: True`` and only
     a measured breach could lower it, so no band / no tolerance read
     as PASS.
  5. A RETRACTED RATIO -- 0.833 / 0.900 (row scans on arms at -46/+45
     deg, x1.45) sized the wrap, and the hard gate then checked the
     midpoint it had just applied against the same range.
  6. A PHYSICAL PROXIMAL CUFF RIM -- the plan's "a UV remap, 0
     triangles" for moving the cuff edge; the rim is geometry.

Plus the flare class the silhouette sweep hit: a max-over-angles radius
divided by a mean-over-angles radius.
"""
from __future__ import annotations

import ast
import hashlib
import json
import pathlib

import numpy as np
import pytest

from factory.qa import wristgates as WG

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
PRODUCER = (REPO_ROOT / "blender_scripts" / "authoring" / "lord_z"
            / "wrist_corrected_candidate.py")
PLAN = (REPO_ROOT / "docs" / "r14" / "evidence" / "phase-2"
        / "WRIST-RECONSTRUCTION-PLAN.md")
SUPERSESSION_JSON = (REPO_ROOT / "docs" / "r14" / "evidence" / "phase-2"
                     / "WRIST-PLAN-SUPERSESSION-2026-09-24.json")
SUPERSESSION_MD = SUPERSESSION_JSON.with_suffix(".md")

#: the plan as chronicle seq 25/26 bound it -- it must stay byte-identical
PLAN_SHA = "c36c242870320fe5a43a5215b32c38c11a6e808bece13cf21c5742b9dca47593"
#: the silhouette sweep's receipt, in the main checkout's builds/
SWEEP_RECEIPT_SHA = ("de7ccc4bd148a6c201d46ea68d5931275b235aba6a69fc3ec2"
                     "b7625ff67520da")
#: candidate d45eec0c, the corrected candidate Gary refused
D45_SHA = "d45eec0c6493f864aa63cb0468d119d2f6cb4f42f1e491674f440e811696ef19"


def _producer():
    from blender_scripts.authoring.lord_z import wrist_corrected_candidate
    return wrist_corrected_candidate


def _integration():
    from blender_scripts.authoring.lord_z import hand_integration
    return hand_integration


def _helper():
    from factory.qa import wrist_measurement
    return wrist_measurement


def _status(name, values):
    return WG.BY_NAME[name].evaluate(values)["status"]


def _raw_measurement(**over):
    """What the Blender half of the producer reads off a corrected mesh:
    raw numbers only, no verdicts and no tags."""
    raw = {
        "slots": ["Material_0.medallion-field.001", "Material_0",
                  "Material_0.001", "af_bracer_black", "af_bracer_gold",
                  "af_wrist_wrap", "af_wrist_skin"],
        "faces_by_material": {"Material_0.medallion-field.001": 2292,
                              "Material_0": 439, "Material_0.001": 449,
                              "af_bracer_black": 612, "af_bracer_gold": 208,
                              "af_wrist_wrap": 300, "af_wrist_skin": 120},
        "faces_without_material": 0,
        "empty_slots": 0,
        "body_materials": ["Material_0.medallion-field.001"],
        "narrow_point_s_mm": 2.5,
        "cuff_border_sliver_faces": 0,
        "degenerate_uv_faces": 0,
    }
    raw.update(over)
    return raw


# =====================================================================
# 1 -- visible connector faces
# =====================================================================

def _legacy_clean_values():
    """The values document the pre-fix producer built for a clean mesh:
    connector 0 as a LITERAL, reference bounds None, no provenance."""
    return {
        "material_names": ["Material_0.medallion-field.001", "Material_0"],
        "visible_faces_by_material": {"Material_0.medallion-field.001": 10,
                                      "Material_0": 5},
        "visible_faces_without_material": 0,
        "empty_material_slots": 0,
        "material_roles": {"Material_0.medallion-field.001": "body",
                           "Material_0": "hand"},
        "connector_faces_visible_outside_bracer": 0,
        "narrow_point_s_mm": 2.0,
        "bracer_window_s_mm": None,
        "connector_max_radius_mm": 40.0,
        "reference_max_radius_mm": None,
        "connector_axial_length_mm": None,
        "reference_axial_bound_mm": None,
        "cuff_border_sliver_faces": 0,
        "degenerate_uv_faces": 0,
    }


def test_1_connector__a_literal_zero_with_no_provenance_is_not_a_pass():
    """The exact document the old producer built. Nothing counted a
    connector face, so the gate may not answer."""
    assert _status("no_structural_connector_face_visible_outside_the_bracer",
                   _legacy_clean_values()) == "UNMEASURED"


def test_1_connector__a_declared_zero_is_not_a_pass():
    M = _helper()
    values = M.assemble({
        "connector_faces_visible_outside_bracer": M.declared(
            0, why="the writer asserted it"),
    })
    assert _status("no_structural_connector_face_visible_outside_the_bracer",
                   values) == "UNMEASURED"


def test_1_connector__the_producer_emits_unmeasured_not_zero():
    W = _producer()
    values = W.build_wrist_values("Left", _raw_measurement(),
                                  source_sha256="a" * 64)
    prov = values["provenance"]["connector_faces_visible_outside_bracer"]
    assert prov["tag"] == "UNMEASURED"
    assert values["connector_faces_visible_outside_bracer"] is None
    assert _status("no_structural_connector_face_visible_outside_the_bracer",
                   values) == "UNMEASURED"


def test_1_connector__an_observed_count_still_fails_and_passes():
    """The positive and negative controls, so the guard is not a gate
    that answers nothing."""
    M = _helper()

    def doc(n):
        return M.assemble({"connector_faces_visible_outside_bracer":
                           M.observed(n, source_sha256="b" * 64,
                                      frame="candidate world",
                                      units="faces",
                                      instrument="test census")})
    gate = "no_structural_connector_face_visible_outside_the_bracer"
    assert _status(gate, doc(786)) == "FAIL"
    assert _status(gate, doc(0)) == "PASS"


# =====================================================================
# 2 -- unknown materials
# =====================================================================

def test_2_unknown_material__is_never_given_the_body_role():
    W = _producer()
    roles = W._roles(["Mystery_Material", "af_bracer_gold"])
    assert roles["Mystery_Material"] == "unknown"


def test_2_unknown_material__fails_ownership_through_the_producer():
    W = _producer()
    raw = _raw_measurement()
    raw["slots"].append("Mystery_Material")
    raw["faces_by_material"]["Mystery_Material"] = 17
    values = W.build_wrist_values("Left", raw, source_sha256="c" * 64)
    assert _status("body_connector_hand_and_bracer_ownership_is_explicit",
                   values) == "FAIL"


def test_2_unknown_material__the_legacy_fallback_was_a_false_pass():
    """Documents the defect: old `_roles` mapped the unknown to body."""
    values = _legacy_clean_values()
    values["material_names"].append("Mystery_Material")
    values["visible_faces_by_material"]["Mystery_Material"] = 17
    values["material_roles"]["Mystery_Material"] = "unknown"
    assert _status("body_connector_hand_and_bracer_ownership_is_explicit",
                   values) != "PASS"


def test_2_debug_prefix__laneA_and_station_red_colours_are_debug_in_any_case():
    M = _helper()
    for name in ("AF_EXTRA_BAND_Left", "STATION_RED_Left", "station_red_x",
                 "af_extra_band_right", "AF_DEBUG_x", "AF_TMP_y",
                 "AF_DIAG_z"):
        assert M.is_debug_material(name), name
    for name in ("Material_0", "af_bracer_gold", "af_wrist_wrap"):
        assert not M.is_debug_material(name), name


def test_2_debug_material__the_integration_refuses_to_append_it():
    HI = _integration()
    offenders = HI.refuse_debug_materials(
        ["Material_0", "AF_EXTRA_BAND_Left", None, "STATION_RED_Right"])
    assert offenders == ["AF_EXTRA_BAND_Left", "STATION_RED_Right"]
    assert HI.refuse_debug_materials(["Material_0", "Material_0.001"]) == []


def test_2_debug_material__gate_1_refuses_every_debug_prefix_not_only_af_extra():
    M = _helper()
    values = M.assemble({"material_names": M.observed(
        ["Material_0", "STATION_RED_Left"], source_sha256="d" * 64,
        frame="material slots", units="names", instrument="slot census")})
    assert _status("no_af_extra_material_in_a_candidate", values) == "FAIL"


# =====================================================================
# 3 -- collapsed UV faces
# =====================================================================

def test_3_collapsed_uv__zero_area_faces_are_counted_wherever_they_sit():
    M = _helper()
    faces = [
        [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)],             # at the origin
        [(0.121514, 0.092641)] * 3,                       # the lone one
        [(0.1, 0.1), (0.2, 0.1), (0.3, 0.1)],             # collinear
        [(0.0, 0.0), (0.1, 0.0), (0.0, 0.1)],             # a real face
    ]
    assert M.collapsed_uv_faces(faces) == [0, 1, 2]


def test_3_collapsed_uv__the_integration_contract_counts_them():
    HI = _integration()
    M = _helper()
    rows = HI.integration_contract(_integration_measured(
        degenerate_uv_faces=M.observed(1040, source_sha256="e" * 64,
                                       frame="final mesh", units="faces",
                                       instrument="uv area < 1e-9")))
    assert rows["zero_degenerate_uv_faces"]["status"] == "FAIL"


def test_3_collapsed_uv__an_uncounted_uv_state_is_unmeasured():
    HI = _integration()
    M = _helper()
    rows = HI.integration_contract(_integration_measured(
        degenerate_uv_faces=M.unmeasured("no active UV layer")))
    assert rows["zero_degenerate_uv_faces"]["status"] == "UNMEASURED"


def test_3_collapsed_uv__an_untagged_count_is_not_a_pass():
    values = {"degenerate_uv_faces": 0}
    assert _status("zero_degenerate_uv_faces_in_the_wrist_band",
                   values) == "UNMEASURED"


def _integration_measured(**over):
    M = _helper()

    def obs(v, units="count"):
        return M.observed(v, source_sha256="f" * 64, frame="final mesh",
                          units=units, instrument="integration census")
    measured = {
        "material_slots": obs(["Material_0.medallion-field.001",
                               "Material_0", "Material_0.001"], "names"),
        "subject_materials": obs(["Material_0.medallion-field.001"], "names"),
        "hand_materials": obs(["Material_0", "Material_0.001"], "names"),
        "faces_by_material": obs({"Material_0.medallion-field.001": 60000,
                                  "Material_0": 4399,
                                  "Material_0.001": 3999}, "faces"),
        "faces_on_empty_slots": obs(0, "faces"),
        "degenerate_uv_faces": obs(0, "faces"),
        "protected_vertices": obs(50000, "vertices"),
        "protected_vertices_changed": obs(0, "vertices"),
    }
    measured.update(over)
    return measured


def test_3_integration_contract__clean_passes_and_appearance_is_deferred():
    HI = _integration()
    rows = HI.integration_contract(_integration_measured())
    for name in ("no_debug_material_in_the_candidate",
                 "every_visible_face_has_a_declared_material_owner",
                 "zero_degenerate_uv_faces",
                 "protected_neighbours_unchanged"):
        assert rows[name]["status"] == "PASS", (name, rows[name])
    # a mesh writer cannot judge appearance; it defers it BY NAME
    assert rows["neutral_appearance_beside_the_target"]["status"] == \
        "UNMEASURED"
    assert rows["neutral_appearance_beside_the_target"]["deferred_to"]


def test_3_integration_contract__a_moved_protected_neighbour_fails():
    HI = _integration()
    M = _helper()
    rows = HI.integration_contract(_integration_measured(
        protected_vertices_changed=M.observed(
            12, source_sha256="f" * 64, frame="final mesh",
            units="vertices", instrument="exact coordinate census")))
    assert rows["protected_neighbours_unchanged"]["status"] == "FAIL"


def test_3_integration_contract__an_unknown_material_fails_ownership():
    HI = _integration()
    M = _helper()
    obs = dict(source_sha256="f" * 64, frame="final mesh",
               instrument="integration census")
    rows = HI.integration_contract(_integration_measured(
        material_slots=M.observed(["Material_0.medallion-field.001",
                                   "Material_0", "Mystery"], units="names",
                                  **obs),
        faces_by_material=M.observed({"Material_0.medallion-field.001": 9,
                                      "Material_0": 4, "Mystery": 3},
                                     units="faces", **obs)))
    assert rows["every_visible_face_has_a_declared_material_owner"][
        "status"] == "FAIL"


def test_3_integration_contract__a_debug_material_fails():
    HI = _integration()
    M = _helper()
    rows = HI.integration_contract(_integration_measured(
        material_slots=M.observed(["Material_0", "AF_EXTRA_BAND_Left"],
                                  source_sha256="f" * 64, frame="slots",
                                  units="names", instrument="slots")))
    assert rows["no_debug_material_in_the_candidate"]["status"] == "FAIL"


# =====================================================================
# 4 -- missing bounds
# =====================================================================

class _FakeVerts:
    def __init__(self, co):
        self._co = np.asarray(co, dtype=np.float64)

    def __len__(self):
        return len(self._co)

    def foreach_get(self, _attr, out):
        out[:] = self._co.reshape(-1)


class _FakeObj:
    def __init__(self, co):
        self.data = type("Me", (), {"vertices": _FakeVerts(co)})()
        self.matrix_world = np.eye(4)


def test_4_missing_bounds__an_envelope_with_no_band_is_not_a_pass():
    """The OLD `_envelope_gate` returned pass: True here."""
    W = _producer()
    obj = _FakeObj([[0.0, 0.0, 0.0]])
    geom = {"Left": {"UNMEASURED": "no writable vertex on this side"},
            "Right": {"UNMEASURED": "no writable vertex on this side"}}
    out = W._envelope_gate(obj, {"Left": {}, "Right": {}}, geom, None)
    assert out["pass"] is False
    assert out["status"] == "UNMEASURED"


def test_4_missing_bounds__no_tolerance_is_unmeasured_not_a_pass():
    W = _producer()
    sides = {"Left": {"breach_count": 0}, "Right": {"breach_count": 0}}
    assert W.envelope_verdict(sides, tolerance_mm=None) == "UNMEASURED"
    assert W.envelope_verdict(sides, tolerance_mm=0.8) == "PASS"
    sides["Right"] = {"breach_count": 3}
    assert W.envelope_verdict(sides, tolerance_mm=0.8) == "FAIL"
    sides["Right"] = {"UNMEASURED": "no band"}
    assert W.envelope_verdict(sides, tolerance_mm=0.8) == "UNMEASURED"


def test_4_missing_bounds__the_producer_supplies_no_bracer_window_it_did_not_measure():
    W = _producer()
    values = W.build_wrist_values("Right", _raw_measurement(),
                                  source_sha256="1" * 64)
    for key in ("bracer_window_s_mm", "reference_max_radius_mm",
                "reference_axial_bound_mm", "connector_max_radius_mm",
                "connector_axial_length_mm"):
        assert values["provenance"][key]["tag"] == "UNMEASURED", key
        assert values[key] is None, key
    for gate in ("wrist_is_the_local_narrow_point_beneath_the_cuff",
                 "connector_max_radius_within_its_reference_bound",
                 "connector_axial_length_within_its_reference_bound"):
        assert _status(gate, values) == "UNMEASURED", gate


def test_4_missing_bounds__observed_values_from_the_producer_are_tagged_with_their_source():
    W = _producer()
    values = W.build_wrist_values("Left", _raw_measurement(),
                                  source_sha256="2" * 64)
    for key in ("material_names", "visible_faces_by_material",
                "visible_faces_without_material", "empty_material_slots",
                "narrow_point_s_mm", "cuff_border_sliver_faces",
                "degenerate_uv_faces"):
        prov = values["provenance"][key]
        assert prov["tag"] == "OBSERVED", key
        assert prov["source_sha256"] == "2" * 64, key
        assert prov["units"] and prov["frame"] and prov["instrument"], key
    assert values["provenance"]["material_roles"]["tag"] == "INFERRED"
    results = {r["gate"]: r["status"] for r in WG.evaluate(values)}
    for gate in ("no_af_extra_material_in_a_candidate",
                 "no_debug_material_owns_visible_faces",
                 "every_visible_face_has_a_declared_material_owner",
                 "body_connector_hand_and_bracer_ownership_is_explicit",
                 "zero_cuff_border_sliver_or_spike_faces",
                 "zero_degenerate_uv_faces_in_the_wrist_band"):
        assert results[gate] == "PASS", (gate, results[gate])


# =====================================================================
# 5 -- a retracted ratio
# =====================================================================

#: every withdrawn figure from WRIST-RECONSTRUCTION-PLAN.md section 0
#: that ever reached executable code, plus the gap ratio derived from it
_WITHDRAWN_LITERALS = {0.833, 0.8665, 0.94, 0.9218, 0.905, 0.975, 0.921,
                       0.923, 0.079, 0.077, 0.0782}


def _float_literals(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, float)}


def test_5_retracted_ratio__no_withdrawn_literal_is_executable():
    found = _float_literals(PRODUCER) & _WITHDRAWN_LITERALS
    assert not found, sorted(found)


def test_5_retracted_ratio__the_named_constants_are_gone():
    W = _producer()
    assert not hasattr(W, "TARGET_WRAP_RATIO")
    assert not hasattr(W, "TARGET_GAP_RATIO")
    source = PRODUCER.read_text(encoding="utf-8")
    assert "TARGET_WRAP_RATIO" not in source
    assert "TARGET_GAP_RATIO" not in source


def test_5_retracted_ratio__no_layout_is_unmeasured_and_refused():
    from blender_scripts.authoring.lord_z import common
    W = _producer()
    with pytest.raises(common.JobError, match="UNMEASURED"):
        W.wrap_layout({})


def test_5_retracted_ratio__a_declared_layout_is_carried_with_its_tag():
    W = _producer()
    layout = W.wrap_layout({"wrap_layout": {
        "wrap_length_mm": {"Left": 39.6, "Right": 38.7},
        "provenance": {"tag": "DECLARED",
                       "why": "a Phase B clay proposal, judged jointly"}}})
    assert layout["wrap_length_mm"] == {"Left": 39.6, "Right": 38.7}
    assert layout["provenance"]["tag"] == "DECLARED"


def test_5_retracted_ratio__a_layout_cannot_claim_observed_without_a_source():
    from blender_scripts.authoring.lord_z import common
    W = _producer()
    with pytest.raises(common.JobError):
        W.wrap_layout({"wrap_layout": {
            "wrap_length_mm": {"Left": 39.6, "Right": 38.7},
            "provenance": {"tag": "OBSERVED"}}})


def test_5_retracted_ratio__the_self_confirming_hard_gate_is_gone():
    """It checked the midpoint it had just applied against the range it
    was taken from. That validates nothing."""
    source = PRODUCER.read_text(encoding="utf-8")
    assert '"wrap_ratio_within_the_target_range": {' not in source


def test_5_retracted_ratio__the_withdrawn_register_names_all_four():
    M = _helper()
    ids = {w["id"] for w in M.WITHDRAWN}
    assert {"self-confirming-ratio-0.9218", "row-scan-wrap-0.833-0.900",
            "purple-wrist-3px", "ring-costs-160-triangles",
            "flare-max-over-mean"} <= ids


# =====================================================================
# 6 -- a physical proximal cuff rim
# =====================================================================

def test_6_cuff_rim__the_plan_is_byte_identical():
    assert hashlib.sha256(PLAN.read_bytes()).hexdigest() == PLAN_SHA


def test_6_cuff_rim__the_supersession_records_a_physical_rim():
    doc = json.loads(SUPERSESSION_JSON.read_text(encoding="utf-8"))
    assert doc["supersedes"]["sha256"] == PLAN_SHA
    rim = doc["rulings"]["proximal_cuff_rim"]
    assert rim["mechanism"] == "PHYSICAL_GEOMETRY"
    assert rim["triangle_cost"] == "UNMEASURED"
    assert "a UV remap, 0 triangles" in rim["withdrawn"]
    assert rim["evidence"]["receipt_sha256"] == SWEEP_RECEIPT_SHA


def test_6_cuff_rim__target_elbow_coverage_is_unmeasured():
    doc = json.loads(SUPERSESSION_JSON.read_text(encoding="utf-8"))
    cov = doc["rulings"]["target_elbow_coverage"]
    assert cov["status"] == "UNMEASURED"
    assert cov["placement_may_use_it"] is False


def test_6_cuff_rim__the_sweep_result_is_quoted_from_its_receipt():
    doc = json.loads(SUPERSESSION_JSON.read_text(encoding="utf-8"))
    sweep = doc["rulings"]["silhouette_sweep_result"]
    assert sweep["receipt_sha256"] == SWEEP_RECEIPT_SHA
    assert sweep["subject_sha256"] == D45_SHA
    assert sweep["flare_before"] == {"Left": 1.079, "Right": 1.081}
    assert sweep["left_cuff_longer_at_ratio_3_2_mm"] == 10.473
    flares = [f for v in sweep["flare_after"].values() for f in v.values()]
    assert min(flares) == 1.1324 and max(flares) == 1.1615


def test_6_cuff_rim__the_markdown_exists_and_names_the_plan():
    text = SUPERSESSION_MD.read_text(encoding="utf-8")
    assert PLAN_SHA in text
    assert SWEEP_RECEIPT_SHA in text


# =====================================================================
# the flare class: max-over-angles against mean-over-angles
# =====================================================================

def test_flare__a_max_over_angles_radius_cannot_divide_a_mean():
    M = _helper()
    cuff = M.radius(55.947, statistic="max_over_angles",
                    centre="fitted_section")
    forearm = M.radius(49.408, statistic="mean_over_angles",
                       centre="fitted_section")
    with pytest.raises(M.MeasurementMismatch):
        M.radius_ratio(cuff, forearm)


def test_flare__two_radii_about_different_centres_cannot_be_compared():
    M = _helper()
    a = M.radius(63.7, statistic="max_over_angles", centre="limb_axis")
    b = M.radius(38.8, statistic="max_over_angles", centre="ring_centroid")
    with pytest.raises(M.MeasurementMismatch):
        M.radius_ratio(a, b)


def test_flare__like_for_like_is_a_ratio():
    M = _helper()
    a = M.radius(50.0, statistic="mean_over_angles", centre="fitted_section")
    b = M.radius(40.0, statistic="mean_over_angles", centre="fitted_section")
    assert M.radius_ratio(a, b) == pytest.approx(1.25)


# =====================================================================
# the provenance rules themselves, through the real gate
# =====================================================================

def test_provenance__observed_without_a_source_hash_is_unmeasured():
    values = {"degenerate_uv_faces": 0,
              "provenance": {"degenerate_uv_faces": {
                  "tag": "OBSERVED", "units": "faces", "frame": "mesh",
                  "instrument": "x"}}}
    assert _status("zero_degenerate_uv_faces_in_the_wrist_band",
                   values) == "UNMEASURED"


def test_provenance__inferred_from_an_untagged_input_is_unmeasured():
    M = _helper()
    values = M.assemble({"degenerate_uv_faces": M.inferred(
        0, inputs=["some_count_nobody_tagged"], how="copied")})
    values["some_count_nobody_tagged"] = 0
    assert _status("zero_degenerate_uv_faces_in_the_wrist_band",
                   values) == "UNMEASURED"


def test_provenance__inferred_from_an_observed_input_can_pass():
    M = _helper()
    values = M.assemble({
        "raw": M.observed(0, source_sha256="3" * 64, frame="mesh",
                          units="faces", instrument="x"),
        "degenerate_uv_faces": M.inferred(0, inputs=["raw"], how="copied"),
    })
    assert _status("zero_degenerate_uv_faces_in_the_wrist_band",
                   values) == "PASS"


def test_provenance__a_declared_defect_still_fails():
    """Direction matters: a DECLARED value can never make a PASS, but a
    writer that asserts a defect is not overruled into silence."""
    M = _helper()
    values = M.assemble({"degenerate_uv_faces": M.declared(
        1040, why="STEP 1 census, not re-run")})
    assert _status("zero_degenerate_uv_faces_in_the_wrist_band",
                   values) == "FAIL"


def test_provenance__an_unknown_tag_is_unmeasured():
    values = {"degenerate_uv_faces": 0,
              "provenance": {"degenerate_uv_faces": {"tag": "TRUSTED"}}}
    assert _status("zero_degenerate_uv_faces_in_the_wrist_band",
                   values) == "UNMEASURED"


def test_provenance__the_mesh_digest_is_a_content_hash():
    M = _helper()
    a = M.content_digest({"co": np.zeros((3, 3), dtype=np.float32),
                          "material_index": np.array([0], dtype=np.int32)})
    b = M.content_digest({"co": np.zeros((3, 3), dtype=np.float32),
                          "material_index": np.array([1], dtype=np.int32)})
    assert len(a) == 64 and a != b
    # the same bytes under a different shape are a different mesh
    c = M.content_digest({"co": np.zeros((9,), dtype=np.float32),
                          "material_index": np.array([0], dtype=np.int32)})
    assert c != a


def test_3_protected_neighbours__exact_coordinates_and_no_tolerance():
    HI = _integration()
    base = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    mask = np.array([True, True, False])
    assert HI.changed_vertex_count(base, mask, base) == 0
    moved = base.copy()
    moved[1, 0] += 1e-7                      # a sub-micron move still counts
    assert HI.changed_vertex_count(base, mask, moved) == 1
    moved = base.copy()
    moved[2, 0] += 5.0                       # an unprotected move does not
    assert HI.changed_vertex_count(base, mask, moved) == 0
    assert HI.changed_vertex_count(base, mask, base[1:]) == 1   # removed
