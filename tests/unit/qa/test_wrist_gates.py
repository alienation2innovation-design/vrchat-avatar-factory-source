"""The eleven wrist gates, against the candidate that shipped past them.

WRITTEN BEFORE THE CORRECTION, as the ruling of 2026-09-24 requires.
Every fixture here is the REFUSED candidate 879702f1, verbatim from
`docs/r14/evidence/phase-2/wrist-audit-2026-09-24.json` at commit
06bd0182, and every test asserts that the gate REFUSES it.

That direction matters. A positive test ("a clean wrist passes") is
satisfied by a gate that passes everything, which is precisely the
state the factory was already in: 879702f1 cleared component count,
boundary edges, non-manifold edges and vertices, degenerate faces, new
self-intersections, connector twist and the triangle ceiling, and Gary
refused it on sight. Only the negative fixture fails against a gate
that does not look.

Each gate also gets a positive control, so a gate that refuses
everything cannot masquerade as a working one, and -- where the ruling
allows a bound to be absent -- an UNMEASURED case proving that absence
is not converted into a pass.
"""
from __future__ import annotations

import json
import pathlib

import pytest

from factory.qa import wristgates as W

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]

AUDIT = (REPO_ROOT / "docs" / "r14" / "evidence" / "phase-2"
         / "wrist-audit-2026-09-24.json")

#: The refused candidate. Not a name -- the digest the audit measured.
REFUSED_SHA = ("879702f16dc007c51c774453db81900f7ae3d51a"
               "12541224d2e66fbd34b2ea14")

#: The bound wrist authority. `radius_max_m` on each loop, measured
#: from the approved GLB by `whole_character_interfaces`, receipted and
#: hashed. These are the reference-derived bounds gate 7 compares to,
#: and this test reads them from the contract rather than restating
#: them, so a change to the authority reaches the gate.
GEOMETRY = (REPO_ROOT / "contracts" / "components" / "lord-z"
            / "pre-authoring-geometry.json")


#: The packet gates (10, 11) read review inputs, not measurements, and
#: carry no provenance guard; everything else a gate reads is tagged.
_PACKET_KEYS = ("close_camera_comparison", "distant_match",
                "closeup_verdicts")



@pytest.fixture(autouse=True)
def _legacy_leaf_target_contract(monkeypatch):
    """These tests exercise the LEGACY wrist-review machinery against the preserved leaf-era contract (HISTORICAL_ONLY, a negative control).  The current rank-1 target is the Astral Diamond; production code is not weakened."""
    import functools
    from factory.qa import reviewevidence as _RE
    from pathlib import Path
    legacy = Path(__file__).resolve().parents[3] / "contracts/reference/lord-z-final-target-legacy-leaf-2026-09-24.json"
    monkeypatch.setattr(_RE, "bound_target", functools.partial(_RE.bound_target, contract=legacy))

def _sha256(path):
    import hashlib
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def _tag(values, *, source_sha256, instrument, declared=(), inferred=None):
    """PROVENANCE for a fixture, so the gate may answer at all.

    Since 2026-09-24 a wrist gate reads a number only when it is tagged
    (`factory.qa.wrist_measurement`). A fixture that is the audit's
    measurement of a real candidate is OBSERVED against that candidate;
    a bound the fixture CHOSE is DECLARED, which can still FAIL a gate
    and can never PASS one; a bound read from the hashed contract is
    INFERRED from it.
    """
    from factory.qa import wrist_measurement as M
    prov = {}
    for key, value in values.items():
        if key in _PACKET_KEYS or key == "provenance" or value is None:
            continue
        if key == "material_roles":
            prov[key] = {"tag": M.DECLARED,
                         "why": "the candidate's declared role map"}
        elif key in declared:
            prov[key] = {"tag": M.DECLARED,
                         "why": "a bound this fixture chose"}
        elif inferred and key in inferred:
            prov[key] = {"tag": M.INFERRED, "inputs": [inferred[key]],
                         "how": "read from the bound authority"}
        else:
            prov[key] = {"tag": M.OBSERVED, "source_sha256": source_sha256,
                         "frame": "candidate world, limb axis s from the "
                                  "wrist station",
                         "units": "per key", "instrument": instrument}
    values["provenance"] = prov
    return values


def _contract_ref():
    return {"path": "contracts/components/lord-z/pre-authoring-geometry.json",
            "sha256": _sha256(GEOMETRY)}


def _reference_max_radius_mm(side):
    doc = json.loads(GEOMETRY.read_text(encoding="utf-8"))
    key = {"Left": "wrist-left", "Right": "wrist-right"}[side]
    return float(doc["interfaces"][key]["loop"]["radius_max_m"]) * 1000.0


# ---------------------------------------------------------------------
# The refused candidate, as measured. Anything a gate reads is here.
# ---------------------------------------------------------------------

#: Eight material slots, one of them empty, and two of them debug
#: materials a board-prep script created to colour-code a region map.
_REFUSED_MATERIALS = [
    "Material_0.medallion-field.001",   # the candidate atlas (body)
    "Material_0",                       # the P-8k Left hand atlas
    "Material_0.001",                   # the P-8k Right hand atlas
    None,                               # slot 3 -- EMPTY
    "AF_EXTRA_BAND_Left",               # DEBUG, flat orange
    "AF_EXTRA_BAND_Right",              # DEBUG, flat orange
    "af_bracer_black",
    "af_bracer_gold",
]

_REFUSED_VISIBLE_FACES = {
    "Material_0.medallion-field.001": 1443 + 849,
    "Material_0": 439,
    "Material_0.001": 449,
    "AF_EXTRA_BAND_Left": 440,
    "AF_EXTRA_BAND_Right": 346,
    "af_bracer_black": 612,
    "af_bracer_gold": 208,
}

#: What the candidate declared. The debug bands are absent from it --
#: which is the defect, not an omission in the fixture.
_REFUSED_ROLES = {
    "Material_0.medallion-field.001": "body",
    "Material_0": "hand",
    "Material_0.001": "hand",
    "af_bracer_black": "bracer",
    "af_bracer_gold": "bracer",
}

#: Per side, verbatim from the audit's `geometry_measured` block.
_REFUSED_GEOMETRY = {
    "Left": {"narrow_point_s_mm": 76.0,
             "connector_max_radius_mm": 63.689,
             "connector_axial_length_mm": 28.113,
             "cuff_border_sliver_faces": 81},
    "Right": {"narrow_point_s_mm": 72.0,
              "connector_max_radius_mm": 63.843,
              "connector_axial_length_mm": 28.166,
              "cuff_border_sliver_faces": 89},
}

#: The bracer covers the station and a little either side. The narrow
#: point must land inside it; on the refused candidate it did not.
_BRACER_WINDOW_MM = [-20.0, 20.0]


def _refused(side="Left", **over):
    """One values document for the refused candidate."""
    geom = _REFUSED_GEOMETRY[side]
    values = {
        "material_names": [n for n in _REFUSED_MATERIALS if n],
        "visible_faces_by_material": dict(_REFUSED_VISIBLE_FACES),
        "visible_faces_without_material": 0,
        "empty_material_slots": 1,
        "material_roles": dict(_REFUSED_ROLES),
        "connector_faces_visible_outside_bracer": (
            440 if side == "Left" else 346),
        "narrow_point_s_mm": geom["narrow_point_s_mm"],
        "bracer_window_s_mm": list(_BRACER_WINDOW_MM),
        "connector_max_radius_mm": geom["connector_max_radius_mm"],
        "reference_max_radius_mm": _reference_max_radius_mm(side),
        "connector_axial_length_mm": geom["connector_axial_length_mm"],
        "reference_axial_bound_mm": 14.0,
        "cuff_border_sliver_faces": geom["cuff_border_sliver_faces"],
        "degenerate_uv_faces": _DEGENERATE_UV[side],
        # the review packet that accompanied the refused candidate
        "close_camera_comparison": {
            "camera_id": None,
            "candidate_view": "after-seam-Left-dorsal-textured.png",
            "target_view": None,
            "target_sha256": None,
            "region": None,
        },
        "distant_match": {"view": "full-front", "verdict": "PASS"},
        "closeup_verdicts": [],
    }
    values.update(over)
    if "provenance" in over:
        return values
    return _tag(values, source_sha256=REFUSED_SHA,
                instrument="wrist-audit-2026-09-24.json at 06bd0182",
                declared=("bracer_window_s_mm", "reference_axial_bound_mm"),
                inferred={"reference_max_radius_mm": _contract_ref()})


def _clean(side="Left", **over):
    """A corrected wrist: what STEP 4 has to produce."""
    values = {
        "material_names": ["Material_0.medallion-field.001",
                           "af_hand_p8k", "af_bracer_black",
                           "af_bracer_gold", "af_connector_structural"],
        "visible_faces_by_material": {
            "Material_0.medallion-field.001": 2292,
            "af_hand_p8k": 888,
            "af_bracer_black": 612,
            "af_bracer_gold": 208,
        },
        "visible_faces_without_material": 0,
        "empty_material_slots": 0,
        "material_roles": {
            "Material_0.medallion-field.001": "body",
            "af_hand_p8k": "hand",
            "af_bracer_black": "bracer",
            "af_bracer_gold": "bracer",
            "af_connector_structural": "connector",
        },
        "connector_faces_visible_outside_bracer": 0,
        "narrow_point_s_mm": 2.5,
        "bracer_window_s_mm": list(_BRACER_WINDOW_MM),
        "connector_max_radius_mm": 41.2,
        "reference_max_radius_mm": _reference_max_radius_mm(side),
        "connector_axial_length_mm": 12.0,
        "reference_axial_bound_mm": 14.0,
        "cuff_border_sliver_faces": 0,
        "degenerate_uv_faces": 0,
        "close_camera_comparison": {
            "camera_id": "wrist-Left-dorsal-85mm",
            "candidate_camera_id": "wrist-Left-dorsal-85mm",
            "target_camera_id": "wrist-Left-dorsal-85mm",
            "candidate_view": "candidate-wrist-Left-dorsal.png",
            "target_view": "target-wrist-Left-dorsal.png",
            "target_sha256": ("df1d92626aad7b7632c6ae08aee363d217cc171b"
                              "c97a0ff1a83e5c5b8e34f3c1"),
            "region": "wrist-Left",
        },
        "distant_match": {"view": "full-front", "verdict": "PASS"},
        "closeup_verdicts": [{"region": "wrist-Left", "verdict": "PASS"},
                             {"region": "wrist-Right", "verdict": "PASS"}],
    }
    values.update(over)
    if "provenance" in over:
        return values
    # a hypothetical corrected mesh, measured: every number OBSERVED
    return _tag(values, source_sha256="c" * 64,
                instrument="the corrected writer's census",
                inferred={"reference_max_radius_mm": _contract_ref()})


def _status(name, values):
    return W.BY_NAME[name].evaluate(values)["status"]


# ---------------------------------------------------------------------
# the fixture is the real measurement, not a story about it
# ---------------------------------------------------------------------

def test_the_fixture_matches_the_committed_audit():
    """If this drifts from the audit the rest of the file proves nothing."""
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    assert audit["subject"]["candidate_sha256"] == REFUSED_SHA
    geom = audit["geometry_measured"]
    for side, expect in _REFUSED_GEOMETRY.items():
        band = geom[side]["connector_band"]
        assert band["max_radius_mm"] == expect["connector_max_radius_mm"]
        assert band["axial_length_mm"] == expect["connector_axial_length_mm"]
        assert (geom[side]["narrowest_section"]["s_mm"]
                == expect["narrow_point_s_mm"])
        assert (geom[side]["sliver_or_spike_faces_within_50mm"]
                == expect["cuff_border_sliver_faces"])


def test_the_reference_bound_comes_from_the_bound_authority():
    """Gate 7's limit is measured, not written in the gate.

    `shape_source` says `approved_glb`: the number descends from the
    surface Gary approved, through an instrument with a receipt digest.
    """
    doc = json.loads(GEOMETRY.read_text(encoding="utf-8"))
    for side, key in (("Left", "wrist-left"), ("Right", "wrist-right")):
        loop = doc["interfaces"][key]["loop"]
        assert loop["shape_source"] == "approved_glb"
        assert _reference_max_radius_mm(side) == pytest.approx(
            loop["radius_max_m"] * 1000.0)
    # and the bound is genuinely below what the connector measured,
    # so the gate is not passing by accident
    assert _reference_max_radius_mm("Left") < 63.689
    assert _reference_max_radius_mm("Right") < 63.843


#: Measured by STEP 1 on the material-only diagnostic. 1,039 of the
#: 1,040 collapse to exactly UV (0, 0); one Left face sits alone at
#: (0.121514, 0.092641) and is degenerate too.
_DEGENERATE_UV = {"Left": 560, "Right": 480}


def test_every_gate_the_ruling_named_exists():
    """Eleven named by Gary, plus one STEP 1 found underneath them."""
    named = [g for g in W.GATES
             if g.name != "zero_degenerate_uv_faces_in_the_wrist_band"]
    assert len(named) == 11
    assert len(W.GATES) == 12
    assert len(W.BY_NAME) == 12


# ---------------------------------------------------------------------
# 1 -- no material whose name begins AF_EXTRA_ may exist
# ---------------------------------------------------------------------

def test_1_af_extra_material__the_refused_candidate_is_refused():
    r = W.BY_NAME["no_af_extra_material_in_a_candidate"].evaluate(_refused())
    assert r["status"] == "FAIL"
    assert r["measured"] == ["AF_EXTRA_BAND_Left", "AF_EXTRA_BAND_Right"]


def test_1_af_extra_material__existing_is_enough_owning_nothing_is_not_a_pass():
    """The ruling says MAY NOT EXIST, not "may not be seen".

    A debug material owning zero faces today is a material the next
    append can attach to something -- which is exactly how these two
    reached a shipped candidate.
    """
    values = _refused(visible_faces_by_material={
        k: v for k, v in _REFUSED_VISIBLE_FACES.items()
        if not k.startswith("AF_EXTRA_")})
    assert _status("no_af_extra_material_in_a_candidate", values) == "FAIL"


def test_1_af_extra_material__a_clean_candidate_passes():
    assert _status("no_af_extra_material_in_a_candidate", _clean()) == "PASS"


# ---------------------------------------------------------------------
# 2 -- no debug material may own visible faces
# ---------------------------------------------------------------------

def test_2_debug_owns_faces__the_786_are_refused():
    r = W.BY_NAME["no_debug_material_owns_visible_faces"].evaluate(_refused())
    assert r["status"] == "FAIL"
    assert r["measured"] == {"AF_EXTRA_BAND_Left": 440,
                             "AF_EXTRA_BAND_Right": 346}
    assert sum(r["measured"].values()) == 786


def test_2_debug_owns_faces__the_board_prep_object_prefix_counts_too():
    """`STATION_RED_<side>` is the object the integration appended from.

    Naming the leaked material was not enough: the prefix that carried
    it is a debug prefix as well.
    """
    values = _refused(visible_faces_by_material={"STATION_RED_Left": 12})
    assert _status("no_debug_material_owns_visible_faces", values) == "FAIL"


def test_2_debug_owns_faces__a_clean_candidate_passes():
    assert _status("no_debug_material_owns_visible_faces", _clean()) == "PASS"


# ---------------------------------------------------------------------
# 3 -- every visible face has a declared material owner
# ---------------------------------------------------------------------

def test_3_owner__the_empty_slot_is_refused():
    r = W.BY_NAME[
        "every_visible_face_has_a_declared_material_owner"].evaluate(
            _refused())
    assert r["status"] == "FAIL"
    assert r["measured"] == {"unowned_faces": 0, "empty_slots": 1}


def test_3_owner__an_empty_slot_with_no_faces_on_it_is_still_refused():
    """Slot 3 owned nothing measurable and is still a defect.

    `material_index` is an integer. A slot that exists is a slot a face
    can point at, and such a face renders with the viewport default --
    neither the body nor a named debug colour, so a name census misses
    it entirely.
    """
    values = _refused(visible_faces_without_material=0, empty_material_slots=1)
    assert _status("every_visible_face_has_a_declared_material_owner",
                   values) == "FAIL"


def test_3_owner__a_clean_candidate_passes():
    assert _status("every_visible_face_has_a_declared_material_owner",
                   _clean()) == "PASS"


# ---------------------------------------------------------------------
# 4 -- body / connector / hand / bracer ownership is explicit
# ---------------------------------------------------------------------

def test_4_roles__the_debug_bands_have_no_role_and_that_is_the_defect():
    r = W.BY_NAME[
        "body_connector_hand_and_bracer_ownership_is_explicit"].evaluate(
            _refused())
    assert r["status"] == "FAIL"
    assert r["measured"]["materials_with_no_declared_role"] == [
        "AF_EXTRA_BAND_Left", "AF_EXTRA_BAND_Right"]


def test_4_roles__a_role_outside_the_four_is_refused():
    """"debug" is not one of the four. Declaring it does not legalise it."""
    roles = dict(_REFUSED_ROLES)
    roles["AF_EXTRA_BAND_Left"] = "debug"
    roles["AF_EXTRA_BAND_Right"] = "debug"
    values = _refused(material_roles=roles)
    r = W.BY_NAME[
        "body_connector_hand_and_bracer_ownership_is_explicit"].evaluate(
            values)
    assert r["status"] == "FAIL"
    assert r["measured"]["roles_outside_the_four"] == ["debug"]


def test_4_roles__a_clean_candidate_passes():
    assert _status("body_connector_hand_and_bracer_ownership_is_explicit",
                   _clean()) == "PASS"


# ---------------------------------------------------------------------
# 5 -- no structural connector face visible outside the bracer
# ---------------------------------------------------------------------

@pytest.mark.parametrize("side,faces", [("Left", 440), ("Right", 346)])
def test_5_exposed_connector__both_sides_are_refused(side, faces):
    r = W.BY_NAME[
        "no_structural_connector_face_visible_outside_the_bracer"].evaluate(
            _refused(side))
    assert r["status"] == "FAIL"
    assert r["measured"] == faces


def test_5_exposed_connector__a_concealed_connector_passes():
    assert _status("no_structural_connector_face_visible_outside_the_bracer",
                   _clean()) == "PASS"


# ---------------------------------------------------------------------
# 6 -- the wrist is the local narrow point beneath the cuff
# ---------------------------------------------------------------------

@pytest.mark.parametrize("side,s", [("Left", 76.0), ("Right", 72.0)])
def test_6_narrow_point__is_distal_inside_the_hand(side, s):
    """Gary's "balloons outward instead of narrowing anatomically",
    measured: the narrowest section is past the station, in the hand."""
    r = W.BY_NAME["wrist_is_the_local_narrow_point_beneath_the_cuff"].evaluate(
        _refused(side))
    assert r["status"] == "FAIL"
    assert r["measured"]["narrow_point_s_mm"] == s
    assert s > _BRACER_WINDOW_MM[1]


def test_6_narrow_point__a_wrist_under_the_cuff_passes():
    assert _status("wrist_is_the_local_narrow_point_beneath_the_cuff",
                   _clean()) == "PASS"


def test_6_narrow_point__no_bracer_window_is_unmeasured_not_a_pass():
    values = _clean(bracer_window_s_mm=[])
    assert _status("wrist_is_the_local_narrow_point_beneath_the_cuff",
                   values) == "UNMEASURED"


# ---------------------------------------------------------------------
# 7 -- connector max radius within its reference-derived bound
# ---------------------------------------------------------------------

@pytest.mark.parametrize("side,measured", [("Left", 63.689),
                                           ("Right", 63.843)])
def test_7_radius__the_swollen_connector_is_refused(side, measured):
    r = W.BY_NAME[
        "connector_max_radius_within_its_reference_bound"].evaluate(
            _refused(side))
    assert r["status"] == "FAIL"
    assert r["measured"]["connector_max_radius_mm"] == measured
    assert r["measured"]["excess_mm"] > 13.0


def test_7_radius__a_connector_inside_the_loop_passes():
    assert _status("connector_max_radius_within_its_reference_bound",
                   _clean()) == "PASS"


def test_7_radius__an_absent_reference_is_unmeasured_never_a_pass():
    """The whole defect was that nothing asked.

    A gate that passes when it cannot find its bound reproduces exactly
    the state 879702f1 shipped in.
    """
    values = _refused()
    values.pop("reference_max_radius_mm")
    assert _status("connector_max_radius_within_its_reference_bound",
                   values) == "UNMEASURED"


# ---------------------------------------------------------------------
# 8 -- connector axial length within its reference-derived bound
# ---------------------------------------------------------------------

@pytest.mark.parametrize("side,measured", [("Left", 28.113),
                                           ("Right", 28.166)])
def test_8_length__the_28mm_connector_is_refused(side, measured):
    r = W.BY_NAME[
        "connector_axial_length_within_its_reference_bound"].evaluate(
            _refused(side))
    assert r["status"] == "FAIL"
    assert r["measured"]["connector_axial_length_mm"] == measured


def test_8_length__the_refused_length_is_the_construction_constant():
    """28.113 and 28.166 are 2 x COLLAR_M restated, not a fit.

    COLLAR_M is 0.014 m in `hand_integration.py`, so the connector was
    always going to be ~28 mm long whatever the anatomy wanted. A
    number that can only come out equal to its own input has measured
    nothing.
    """
    from blender_scripts.authoring.lord_z import hand_integration as HI
    assert HI.COLLAR_M == 0.014
    for side in ("Left", "Right"):
        measured = _REFUSED_GEOMETRY[side]["connector_axial_length_mm"]
        assert abs(measured - 2000.0 * HI.COLLAR_M) < 0.2


def test_8_length__a_shortened_connector_passes():
    assert _status("connector_axial_length_within_its_reference_bound",
                   _clean()) == "PASS"


def test_8_length__an_absent_bound_is_unmeasured_never_a_pass():
    values = _refused()
    values.pop("reference_axial_bound_mm")
    assert _status("connector_axial_length_within_its_reference_bound",
                   values) == "UNMEASURED"


# ---------------------------------------------------------------------
# 9 -- zero cuff-border sliver or spike faces
# ---------------------------------------------------------------------

@pytest.mark.parametrize("side,faces", [("Left", 81), ("Right", 89)])
def test_9_slivers__both_sides_are_refused(side, faces):
    r = W.BY_NAME["zero_cuff_border_sliver_or_spike_faces"].evaluate(
        _refused(side))
    assert r["status"] == "FAIL"
    assert r["measured"] == faces


def test_9_slivers__one_sliver_is_still_a_failure():
    assert _status("zero_cuff_border_sliver_or_spike_faces",
                   _clean(cuff_border_sliver_faces=1)) == "FAIL"


def test_9_slivers__a_clean_border_passes():
    assert _status("zero_cuff_border_sliver_or_spike_faces",
                   _clean()) == "PASS"


# ---------------------------------------------------------------------
# 10 -- a matched close-camera target comparison is mandatory
# ---------------------------------------------------------------------

def test_10_comparison__the_refused_packet_had_no_target_in_it():
    r = W.BY_NAME[
        "matched_close_camera_target_comparison_is_present"].evaluate(
            _refused())
    assert r["status"] == "FAIL"
    # every field is a FILE to open now (factory/qa/reviewevidence.py);
    # the refused packet named one candidate view and opened nothing
    assert set(r["measured"]["missing"]) == {
        "target_image", "target_presentation", "candidate_blend",
        "candidate_image", "candidate_receipt", "region"}


def test_10_comparison__two_different_cameras_are_not_a_comparison():
    """Both views present and framed, and still not matched.

    The refused packet's boards were rendered from cameras placed per
    blend; a target shot from somewhere else proves nothing about a
    silhouette.
    """
    packet = dict(_clean()["close_camera_comparison"])
    packet["target_camera_id"] = "wrist-Left-dorsal-50mm"
    values = _clean(close_camera_comparison=packet)
    r = W.BY_NAME[
        "matched_close_camera_target_comparison_is_present"].evaluate(values)
    assert r["status"] == "FAIL"
    # the target is one generated image: any camera claimed for it refuses
    assert any("ONE GENERATED IMAGE" in x for x in r["measured"]["refusals"])


def test_10_comparison__a_matched_packet_passes(tmp_path):
    # Labels no longer pass; opened, hashed, receipt-bound files do.
    # The on-disk evidence builder lives with the packet-evidence tests.
    from test_wrist_packet_evidence import Scenario
    s = Scenario(tmp_path)
    assert _status("matched_close_camera_target_comparison_is_present",
                   _clean(close_camera_comparison=s.claim())) == "PASS"


# ---------------------------------------------------------------------
# 11 -- a distant match cannot approve a failed close-up
# ---------------------------------------------------------------------

def test_11_distant__a_green_full_front_cannot_carry_a_failed_wrist():
    """The record_not_live class, in its visual form.

    This is the shape the refused review actually had: a full-character
    front render that matched, and a wrist nobody had framed.
    """
    values = _clean(
        distant_match={"view": "full-front", "verdict": "PASS"},
        closeup_verdicts=[{"region": "wrist-Left", "verdict": "FAIL"},
                          {"region": "wrist-Right", "verdict": "PASS"}])
    r = W.BY_NAME["a_distant_match_cannot_approve_a_failed_closeup"].evaluate(
        values)
    assert r["status"] == "FAIL"
    assert r["measured"]["failed_closeups"] == ["wrist-Left"]
    assert r["measured"]["distant_match"]["verdict"] == "PASS"


def test_11_distant__no_closeup_at_all_is_unmeasured_not_a_pass():
    """The refused packet's exact shape: distant PASS, nothing framed.

    Reading an empty close-up list as "no failures" is how a distant
    match came to stand in for a wrist inspection.
    """
    r = W.BY_NAME["a_distant_match_cannot_approve_a_failed_closeup"].evaluate(
        _refused())
    assert r["status"] == "UNMEASURED"
    assert r["measured"]["closeup_verdicts"] == []


def test_11_distant__all_closeups_passing_passes(tmp_path):
    # a PASS close-up counts only with opened, candidate-bound evidence
    from test_wrist_packet_evidence import Scenario
    left, right = Scenario(tmp_path / "L"), Scenario(tmp_path / "R",
                                                     side="Right")
    right.blend.write_bytes(left.blend.read_bytes())   # one candidate
    assert _status("a_distant_match_cannot_approve_a_failed_closeup",
                   _clean(closeup_verdicts=[left.verdict("PASS"),
                                            right.verdict("PASS")])
                   ) == "PASS"


# ---------------------------------------------------------------------
# 12 -- zero degenerate-UV faces (NOT one of the eleven)
# ---------------------------------------------------------------------

@pytest.mark.parametrize("side,faces", [("Left", 560), ("Right", 480)])
def test_12_degenerate_uv__the_collapsed_band_is_refused(side, faces):
    r = W.BY_NAME["zero_degenerate_uv_faces_in_the_wrist_band"].evaluate(
        _refused(side))
    assert r["status"] == "FAIL"
    assert r["measured"] == faces


def test_12_degenerate_uv__material_correction_does_not_touch_it():
    """The point of the twelfth gate, and of STEP 1.

    Removing the debug materials changed 786 faces' ownership and not
    one of their UVs. The defect was invisible before only because a
    flat orange was painted over it.
    """
    material_fixed = _refused(
        material_names=["Material_0.medallion-field.001", "Material_0"],
        visible_faces_by_material={"Material_0.medallion-field.001": 62256,
                                   "Material_0": 3975},
        empty_material_slots=0,
        material_roles={"Material_0.medallion-field.001": "body",
                        "Material_0": "hand"})
    assert _status("no_af_extra_material_in_a_candidate",
                   material_fixed) == "PASS"
    assert _status("zero_degenerate_uv_faces_in_the_wrist_band",
                   material_fixed) == "FAIL"


def test_12_degenerate_uv__a_uv_authored_band_passes():
    assert _status("zero_degenerate_uv_faces_in_the_wrist_band",
                   _clean()) == "PASS"


def test_12_degenerate_uv__a_colour_sampled_at_a_collapsed_uv_is_one_texel():
    """The probe error this gate exists to make unrepeatable.

    `colour_by_station` reported "purple-skin, share 1.00" across
    s = -10..+55 mm on a band that renders flat pale metal, because
    every face there points at UV (0, 0) -- base (0.0824, 0.0588,
    0.1608), metallic 0.9961. A confident colour over a wide region and
    a single sampled texel are indistinguishable unless the UV AREA is
    measured, so the probe now measures it and reports DEGENERATE_UV
    instead of a colour.
    """
    from blender_scripts.authoring.lord_z import wrist_material_diagnostic as D
    # the texel every collapsed face lands on, classified
    assert D._classify((0.0824, 0.0588, 0.1608)) == "purple-skin"
    # which is a true statement about one pixel and says nothing about
    # 39,165 mm2 of surface
    source = pathlib.Path(D.__file__).read_text(encoding="utf-8")
    assert "DEGENERATE_UV" in source
    assert "uv_area < 1e-9" in source


# ---------------------------------------------------------------------
# the whole refused candidate, through every gate at once
# ---------------------------------------------------------------------

def test_the_refused_candidate_fails_eleven_gates_and_measures_the_twelfth():
    """What SHOULD have happened on 2026-09-24.

    Eleven FAIL and one UNMEASURED -- the close-up verdict list, empty
    because nobody had looked. Not one of these twelve existed when the
    candidate was built, which is why it reported a complete PASS.
    """
    results = {r["gate"]: r["status"]
               for r in W.evaluate(_refused("Left"))}
    assert len(results) == 12
    failed = sorted(g for g, s in results.items() if s == "FAIL")
    unmeasured = sorted(g for g, s in results.items() if s == "UNMEASURED")
    assert sorted(g for g, s in results.items() if s == "PASS") == []
    assert unmeasured == ["a_distant_match_cannot_approve_a_failed_closeup"]
    assert len(failed) == 11


def test_a_corrected_candidate_passes_every_gate(tmp_path):
    """The positive control for the whole set.

    Without it, eleven gates that refuse everything would look exactly
    like eleven gates that work.
    """
    from test_wrist_packet_evidence import Scenario
    s = Scenario(tmp_path)
    values = _clean("Left", close_camera_comparison=s.claim(),
                    closeup_verdicts=[s.verdict("PASS")])
    results = {r["gate"]: r["status"] for r in W.evaluate(values)}
    assert set(results.values()) == {"PASS"}, results


def test_none_of_the_eleven_was_reachable_before_this_module():
    """The gates that DID run on 879702f1, named, so the gap is legible.

    The integration writer checked component count, boundary edges,
    non-manifold edges and vertices, degenerate faces, new
    self-intersections, connector twist and the triangle ceiling. Not
    one of them reads a material, a radius, a station or a camera.
    """
    from factory.motion import gates as library
    library_names = set(getattr(library, "GATE_LIBRARY", {}))
    for name in W.REGISTERED_GATE_NAMES:
        assert name not in library_names, (
            f"{name} is already in the live library; this module is "
            f"supposed to be introducing it")
